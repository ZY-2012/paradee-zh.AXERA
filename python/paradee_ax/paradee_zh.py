"""Bilingual (English + Mandarin, including sentences that mix them) runtime for our exported
Paradee graph. Pure onnxruntime + misaki; no torch needed to synthesize.

This is our fork of vendor/paradee/paradee/tts.py, kept in scripts/ because AGENTS.md #3 forbids
editing vendor/. Differences that matter:

  * Mandarin G2P: misaki.zh.ZHG2P(version="1.1") with an `en_callable` that phonemizes in-sentence
    English with misaki's English G2P. AGENTS.md #4: without it every English word in a Chinese
    sentence is silently dropped (`❓`) -- the audio just misses those words.
  * OOV is an ASSERTION at inference as well as at corpus time (AGENTS.md #2). Upstream silently
    filters `if c in self.vocab`; a typo in a front end would then be an inaudible hole.
  * Sentence splitting understands 。！？…；（Chinese) as well as .!?… .
  * Chunking cuts on a phoneme boundary: a Chinese sentence has few spaces, so upstream's
    `ps.rfind(" ", 0, 510)` can return -1 and then hard-cut mid-syllable.
  * The graph exposes `durations` as a real output (see scripts/export_paradee_zh_en.py), so
    with_timestamps() does not depend on an internal node name like "/Clip_output_0".
    Timestamps for Mandarin are word-level-approximate: misaki's zh G2P returns no per-word tokens,
    so the durations are spread over the sentence's characters in proportion to their phoneme count.
  * P4 (deterministic inference): the v1.0 graph drew its excitation noise with `torch.randn_like`
    INSIDE the head, so the same phonemes twice gave different audio (measured max|dw| 0.13-0.24,
    0.12-0.38 UTMOS between two calls of one sentence). The P4 graph instead takes that noise as a
    4th input, and this runtime supplies it from `excitation_noise()`: iid N(0,1) exactly as in
    training, but seeded by (PARADEE_ZH_NOISE_SEED, phonemes, voice row, speed). Two calls of the
    same request are therefore byte-identical. The v1.0 graph still loads and behaves as before --
    the feed only grows when the session actually declares a `noise` input.

usage:
  from paradee_ax import ParadeeAX
  tts = ParadeeAX("models", threads=4, warmup=True)   # hybrid: decoder CPU + head NPU
  wav = tts("帮我 check 一下 latency。", voice="zh")
  wav, words = tts.with_timestamps("hello there", voice="af_heart")
  # v1.2.1 product switches (both default to the conservative side):
  #   PARADEE_ZH_JOIN=0       -> v1.2 behaviour, every Kokoro call's own lead-in/tail-out kept
  #   PARADEE_ZH_TOLERANT=1   -> drop unreadable text instead of raising OOVError; see last_dropped
"""
import json, math, os, re, warnings, zlib
import numpy as np
import onnxruntime as ort

# Keep in sync with the release tag and pyproject.toml (read dynamically by setuptools).
__version__ = "1.2.1"

SAMPLE_RATE = 24000
MAX_PHONEMES = 510
FRAME_HOP = 600              # samples per duration frame = 2 * vhead.FHOP (300); sum(durations) * FRAME_HOP == len(wave)
# P4: deterministic excitation. The seed is part of the deployed contract -- change it and every
# waveform changes (still deterministically). Override for A/B, not for shipping.
NOISE_SEED = int(os.environ.get("PARADEE_ZH_NOISE_SEED", "20261115"))
# noise frames per phoneme-token. Measured on 400 (held-out sentence, voice) pairs with the shipped
# weights: p50 2.49, p95 2.74, p99 2.80, max 2.82 -> 4.0 is a 42% margin. If a longer utterance ever
# exceeds it the GRAPH tiles the buffer (deterministic, noise repeats once) instead of failing.
NOISE_FRAMES_PER_TOKEN = 4.0
NOISE_MIN_FRAMES = 32
_warned_short_noise = False

# --- join: remove the dead air every Kokoro call puts around its own speech (v1.2.1) ----------------
# A call returns ~0.3 s of silence in front of the speech and ~0.6-0.8 s behind it. That is teacher
# legacy, not a bug -- for ONE utterance it sounds like a natural onset and tail. But `__call__`
# concatenates one call per sentence and `_split()` adds one per chunk, so the same silence is
# copied at every junction: measured 870 ms inside a long sentence and 755-935 ms between sentences
# (19.8 % of a 5-sentence paragraph, reference/research/product-levers.md 3.2).
#
# We trim the two INNER edges of every piece and put a fixed pause back:
#     piece head : keep EDGE_HEAD_KEEP_MS of it   (only for pieces that are not the very first)
#     piece tail : keep EDGE_TAIL_KEEP_MS of it   (only for pieces that are not the very last)
#     then append PAUSE_SEAM_MS / PAUSE_SENTENCE_MS of zeros
# => an intra-sentence seam is 120+50+0 = 170 ms and a sentence gap is 120+50+120 = 290 ms, both
#    independent of how long the model's own silence happened to be.
# Only samples below SILENCE_DB (relative to the piece peak, 10 ms frames -- the same instrument that
# produced the numbers above) are ever discarded, plus a short FADE_MS cosine fade at the cut to avoid
# a click; reference/research/runtime-join-tolerance.md P-J3 proves both on the shipped artifacts.
# The first piece's head and the last piece's tail are NEVER touched (P2 showed that trimming the
# tail of a standalone utterance costs UTMOS; we only touch junctions).
JOIN = os.environ.get("PARADEE_ZH_JOIN", "1") != "0"
EDGE_HEAD_KEEP_MS = 50
EDGE_TAIL_KEEP_MS = 120
PAUSE_SEAM_MS = 0            # junction between two <=MAX_PHONEMES chunks of ONE sentence
PAUSE_SENTENCE_MS = 120      # junction between two sentences
SILENCE_DB = -40.0
SILENCE_FRAME = 240          # 10 ms at 24 kHz
SUSTAIN_FRAMES = 8           # 80 ms of sustained speech marks the real onset/offset, not a noise burst
FADE_MS = 5

# --- tolerant front end (v1.2.1) --------------------------------------------------------------------
# AGENTS.md #2 makes an OOV a hard error on purpose: a silently dropped English word in a mixed
# sentence is an inaudible hole. But a user who pastes "详见 https://..." or "好的👍" gets NOTHING
# read at all (measured: 5 hard-error classes in a 29-input battery, product-levers.md 4.2). So the
# strict behaviour stays the DEFAULT and tolerant is opt-in:
#   PARADEE_ZH_TOLERANT=1  ->  strip URLs/emails/emoji/other scripts, drop characters that produce
#                              out-of-vocabulary phonemes, and RECORD every drop in `last_dropped`
#                              (a list of {kind, text, why}); never silent, never a traceback.
TOLERANT = os.environ.get("PARADEE_ZH_TOLERANT", "0") == "1"
# Anything outside these classes cannot be read by this model at all (Korean, emoji, control codes,
# Cyrillic, zero-width...). Mandarin punctuation is kept because the G2P maps it to prosody marks.
_CJK_RANGES = ((0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x2FA1F))
_CJK_PUNCT = set("，。！？；：、（）《》【】「」『』…—–～·〈〉〔〕")
_LINK_RE = re.compile(r"(?:https?://|ftp://|www\.)[^\s\u3400-\u9fff\uf900-\ufaff]*", re.I)
_MAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_ODD_WS = re.compile(r"[^\S ]")   # tab / newline / full-width space -> plain space before the G2P


def excitation_noise(phonemes, voice_row, speed, n_tokens, seed=None):
    """The head's excitation noise as a pure function of the request.

    iid standard normal, the same distribution the model was trained with -- only the SOURCE is now
    seeded instead of `torch.randn_like` inside the graph. Deterministic across processes and
    platforms (numpy PCG64 + SeedSequence, not Python's randomised hash()).

    Length comes from the token count because the exact length is 600 * sum(durations) and the
    durations are predicted by the text side: asking the graph for them in a first pass costs a full
    forward (ORT does not prune per requested output: 179 vs 192 ms measured), which would nearly
    double TTFC. So we send a padded buffer and let the graph Slice/Tile it to the exact length.
    """
    seed = NOISE_SEED if seed is None else seed
    frames = int(math.ceil(NOISE_FRAMES_PER_TOKEN * max(n_tokens, 1) / max(float(speed), 0.25))) + NOISE_MIN_FRAMES
    rng = np.random.default_rng([int(seed), zlib.crc32(phonemes.encode("utf-8")),
                                 int(voice_row), int(round(float(speed) * 1000))])
    return rng.standard_normal((1, frames * FRAME_HOP), dtype=np.float32)


def split_sentences(text):
    """Sentence split that does not cut through numbers or dotted tokens.

    A '.' ends a sentence only when the next character is not alphanumeric, so "3.5%", "v1.2.3" and
    ".env" survive while "Hello. World." still splits. CJK terminators (。！？；…) always split.
    """
    out, buf = [], []
    i, n = 0, len(text)
    while i < n:
        cut = False
        c = text[i]
        if c == ".":
            nxt = text[i + 1] if i + 1 < n else ""
            cut = not nxt.isalnum()
        else:
            cut = c in "。！？；;!?…\n"
        buf.append(c)
        i += 1
        if cut:
            seg = "".join(buf).strip()
            if seg:
                out.append(seg)
            buf = []
    seg = "".join(buf).strip()
    if seg:
        out.append(seg)
    return out


# --- text normalisation ---------------------------------------------------------------------------
# Input patterns the Mandarin G2P gets measurably wrong (runtime-contract-audit.md §5, §11):
#   currency   "¥1,280"  -> OOVError (the symbol has no phonemes; a loud failure, but a failure)
#   thousands  "1,280"   -> read as "one ... 280" (the comma survives into the phoneme stream)
#   ISO dates  "2024-03-05" -> "2024" + "negative three" + "negative five"
#   symbols    "-5℃"/"3×5"/"≈20" -> OOVError on ℃ ‰ ≤ ≥ ≈ × ÷ or a wrong reading
#   phone/IDs  "13800138000", "010-6234-5678" -> read as 一百三十八亿… instead of digit by digit
#   ranges     "3-5天" -> "三负五" (hyphen read as a minus sign)
#   clock      "9:30" -> the colon is dropped
# Each is rewritten into a form the G2P already reads correctly ("1280元", "2024年3月5日",
# "负5摄氏度", "13800138000" digit-by-digit, "3到5天", "9点30分").
# Ordinary Chinese/English text is returned byte-identical, so this cannot change existing behaviour.
# NOTE: the corpus generator wraps its G2P with this same function, so a future corpus rebuild shares it.
_CURRENCY = {"HK$": "港元", "US$": "美元", "¥": "元", "￥": "元", "$": "美元", "€": "欧元", "£": "英镑"}
_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_ISO_DATE = re.compile(r"(?<!\d)(\d{4})[-–—/](\d{1,2})[-–—/](\d{1,2})(?!\d)[ \t]*")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_CURRENCY_NUM = re.compile("(" + "|".join(re.escape(k) for k in sorted(_CURRENCY, key=len, reverse=True)) + r")\s*(" + _NUM + ")")


_SYMBOLS = {"℃": "摄氏度", "℉": "华氏度", "‰": "千分之", "°": "度", "×": "乘以", "÷": "除以",
            "≈": "约", "≤": "小于等于", "≥": "大于等于", "±": "正负", "→": "到", "～": "到", "~": "到"}
_SYMBOLS_RE = re.compile("|".join(re.escape(k) for k in sorted(_SYMBOLS, key=len, reverse=True)))
_CN_DIGIT = "零一二三四五六七八九"
# identifier-like digit runs: a phone/order number is read digit by digit, a quantity is not.
_PHONE_GROUPS = re.compile(r"(?<![\d.])0?\d{2,4}(?:-\d{3,5}){1,3}(?![\d.])")   # 010-6234-5678, 400-800-1234
_LONG_DIGITS = re.compile(r"(?<![\d.])\d{10,}(?![\d.])")                       # 13800138000, 20240305001
_RANGE = re.compile(r"(?<=\d)\s*[-–—]\s*(?=\d)")                               # 3-5 -> 3到5 (after phones)
_PCT_RANGE = re.compile(r"(?<=%)\s*[-–—]\s*(?=\d+(?:\.\d+)?\s*%)")              # 10%-20% -> 10%到20%
_NEGATIVE = re.compile(r"(?<![\d.\w])-(?=\d)")                                  # -5 -> 负5
_CLOCK = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?![\d:])")                       # 9:30 -> 9点30分


def _digit_by_digit(m):
    return "".join(_CN_DIGIT[int(c)] for c in m.group(0) if c.isdigit())


def normalize_text(text, lang="zh"):
    """Rewrite the patterns above into what the G2P reads correctly; everything else is untouched.

    `lang` gates the rules: every rewrite below emits MANDARIN characters (元 / 到 / 负 / 点),
    so applying it to English text corrupts it -- "$ 31 million" became "31美元 million", and
    "2013 - 2015" became "2013到2015" (24/8,000 sentences = 0.30% of the en bucket). The English
    G2P (misaki) already reads currency and ranges correctly, so non-zh callers must pass their
    language and get the text back verbatim. Default stays "zh" so old call sites are unchanged.
    """
    lk = str(lang).lower()
    if not (lk.startswith("zh") or lk in ("z", "cmn")):
        return text
    if (not any(c in text for c in "¥￥$€£") and "," not in text and not _ISO_DATE.search(text)
            and not _SYMBOLS_RE.search(text) and not _PHONE_GROUPS.search(text)
            and not _LONG_DIGITS.search(text) and not re.search(r"\d\s*[-–—]\s*\d", text)
            and not _PCT_RANGE.search(text)
            and not re.search(r"(?<![\d.\w])-\d", text) and not _CLOCK.search(text)):
        return text                                         # fast path: nothing to do
    text = _ISO_DATE.sub(lambda m: f"{m.group(1)}年{int(m.group(2))}月{int(m.group(3))}日", text)
    text = _CURRENCY_NUM.sub(lambda m: m.group(2).replace(",", "") + _CURRENCY[m.group(1)], text)
    text = _THOUSANDS.sub("", text)
    text = _SYMBOLS_RE.sub(lambda m: _SYMBOLS[m.group(0)], text)
    text = _PHONE_GROUPS.sub(_digit_by_digit, text)         # before the range rule: a phone's '-' is not a range
    text = _LONG_DIGITS.sub(_digit_by_digit, text)
    text = _CLOCK.sub(lambda m: f"{m.group(1)}点整" if m.group(2) == "00" else f"{m.group(1)}点{m.group(2)}分", text)
    text = _PCT_RANGE.sub("到", text)                       # before _RANGE: the char before '-' is '%'
    text = _RANGE.sub("到", text)
    return _NEGATIVE.sub("负", text)


class OOVError(AssertionError):
    pass


def _readable(c):
    """Can this character reach the phoneme inventory at all?

    Whitelist, not blacklist: printable ASCII (the English G2P handles it), CJK ideographs (the
    Mandarin G2P handles them), CJK punctuation, typographic quotes/dashes and whitespace. Everything
    else -- emoji, Hangul, Cyrillic, control codes, zero-width joiners -- has no phonemes in our
    178-slot vocabulary and would abort the whole sentence.
    """
    if c in _CJK_PUNCT or c in " \t\n":
        return True
    if " " <= c <= "~":
        return True
    o = ord(c)
    if 0x2010 <= o <= 0x201F or 0x3000 <= o <= 0x303F:
        return True                          # typographic dashes/quotes, CJK symbols & punctuation
    return any(lo <= o <= hi for lo, hi in _CJK_RANGES)


def strip_links(text, dropped=None):
    """Tolerant stage 1: remove URLs / e-mail addresses. Returns the text unchanged if there is none.

    Without this, "详见 https://a.com" reads "https" as three English words. We delete rather than
    substitute ("链接") so the tolerant front end never invents speech the user did not write.
    """
    out = text
    if "://" in out or "www." in out.lower():
        out, n = _LINK_RE.subn("", out)
        if n and dropped is not None:
            dropped.append({"kind": "url", "text": text.strip()[:80], "why": f"{n} URL(s) removed"})
    if "@" in out:
        out, n = _MAIL_RE.subn("", out)
        if n and dropped is not None:
            dropped.append({"kind": "email", "text": text.strip()[:80], "why": f"{n} e-mail(s) removed"})
    return out


def strip_unreadable(text, dropped=None):
    """Tolerant stage 2: remove characters outside `_readable()`. Returns text unchanged if none.

    MUST run AFTER `normalize_text`, not before: normalize turns "¥1,280" / "-5℃" / "3×5" into
    readable Mandarin ("1280元" / "负5摄氏度" / "3乘以5"), and those source symbols are themselves
    outside `_readable()`. Sanitising first swallowed the currency/temperature symbols and made the
    tolerant arm READ LESS than the strict arm correctly reads (caught by the battery, P-T4).
    """
    bad = [c for c in dict.fromkeys(text) if not _readable(c)]
    if not bad:
        return text
    if dropped is not None:
        dropped.append({"kind": "unreadable", "text": "".join(bad),
                        "why": "not CJK/ASCII punctuation: this model has no phoneme for it"})
    return "".join(c for c in text if _readable(c))


def sanitize_text(text, dropped=None):
    """Both tolerant stages in order, without a normalize pass in between (corpus identity check)."""
    return strip_unreadable(strip_links(text, dropped), dropped)


def _audible_bounds(x, ref_peak=None, thr_db=SILENCE_DB, frame=SILENCE_FRAME):
    """(first, last, frame_peak) of the region above `thr_db` relative to `ref_peak` (default: x's own
    loudest 10 ms frame).

    FIRST/LAST frame above the threshold, deliberately with no "sustained speech" test: that way every
    discarded sample sits in a frame that is below the threshold, which is what makes "no audible
    energy was cut" provable (reference/research/runtime-join-tolerance.md P-J3) instead of argued.
    A sustained-run test (>=3 frames) was measured and rejected: it changes no gap by more than 10 ms
    but it starts discarding brief 30 ms noise bursts that ARE above the threshold.

    Same -40 dB / 10 ms ruler that measured 870 ms / 755-935 ms (product-levers.md 3.2). `ref_peak`
    exists because a sentence can be a few dB quieter than its neighbour: its tail is then inaudible
    relative to the paragraph even though it is above x's own threshold.
    """
    n = int(len(x)) // frame
    if n <= 0:
        return 0, int(len(x)), 0.0
    fr = np.asarray(x[:n * frame], dtype=np.float64).reshape(n, frame)
    e = np.sqrt((fr * fr).mean(axis=1))
    peak = float(e.max()) if e.size else 0.0
    ref = peak if ref_peak is None else max(peak, float(ref_peak))
    if ref <= 0.0:
        return 0, 0, peak
    idx = np.nonzero(20.0 * np.log10(np.maximum(e, 1e-12) / ref) > thr_db)[0]
    if idx.size == 0:
        return 0, 0, peak
    return int(idx[0]) * frame, int(idx[-1] + 1) * frame, peak


def trim_piece(wave, keep_head, keep_tail, fade_ms=FADE_MS, sample_rate=SAMPLE_RATE, ref_peak=None):
    """Trim the lead-in / tail-out silence of ONE model call. Returns (kept, head_cut_samples).

    `keep_head` / `keep_tail` are the number of samples to retain BEYOND the first/last audible frame
    on that side; pass None to leave that side untouched (first and last piece of a request).
    Only sub-`SILENCE_DB` samples are discarded, plus a `fade_ms` cosine fade across the cut so the
    transition cannot click. The kept samples are the original samples, not resampled or mixed.

    The cut is decided on FRAME RMS (-40 dB, 10 ms) and NOT on the sample peak: a discarded 10 ms
    frame routinely contains samples ~8 dB above its own RMS (measured crest on this artifact: frame
    peak 0.238 vs sample peak 0.594 = 8 dB), so enforcing the sample peak would keep every noise tail
    and the trim would never fire. What the criterion therefore proves is "no discarded FRAME carries
    audible energy"; the discarded regions' sample peak is reported alongside (2.7 % of the file's
    sample peak, i.e. -31 dB, inside a -40 dB noise tail).
    """
    a, b, _peak = _audible_bounds(wave, ref_peak=ref_peak)
    if b <= a:                                   # nothing audible in this piece
        return wave[:0], len(wave)
    n = len(wave)
    head_cut = 0 if keep_head is None else max(0, a - int(round(keep_head)))
    tail_cut = 0 if keep_tail is None else max(0, n - b - int(round(keep_tail)))
    kept = np.array(wave[head_cut:n - tail_cut if tail_cut else None], dtype=wave.dtype, copy=True)
    fade = max(1, int(round(fade_ms * sample_rate / 1000.0)))
    if head_cut and len(kept) > fade:
        kept[:fade] *= np.linspace(0.0, 1.0, fade, dtype=kept.dtype)
    if tail_cut and len(kept) > fade:
        kept[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=kept.dtype)
    return kept, head_cut


class ParadeeZhEn:
    def __init__(self, model_path, config_path, threads=1, provider="CPUExecutionProvider",
                 join=None, tolerant=None, edge_head_keep_ms=None, edge_tail_keep_ms=None,
                 pause_seam_ms=None, pause_sentence_ms=None):
        """`join` / `tolerant` default to PARADEE_ZH_JOIN (on) / PARADEE_ZH_TOLERANT (off).

        join      : trim the dead air at every junction between pieces (v1.2.1). None = env/default.
        tolerant  : drop unreadable text instead of raising OOVError. Default OFF, on purpose: strict
                    is the contract (AGENTS.md #2), tolerant is a product convenience.
        """
        cfg = json.load(open(config_path, encoding="utf-8"))
        self.vocab = cfg["vocab"]
        self.voices = cfg["voices"]
        self.languages = cfg.get("languages", {})
        self.sample_rate = cfg.get("sample_rate", SAMPLE_RATE)
        self.join = JOIN if join is None else bool(join)
        self.tolerant = TOLERANT if tolerant is None else bool(tolerant)
        self.edge_head_keep_ms = EDGE_HEAD_KEEP_MS if edge_head_keep_ms is None else float(edge_head_keep_ms)
        self.edge_tail_keep_ms = EDGE_TAIL_KEEP_MS if edge_tail_keep_ms is None else float(edge_tail_keep_ms)
        self.pause_seam_ms = PAUSE_SEAM_MS if pause_seam_ms is None else float(pause_seam_ms)
        self.pause_sentence_ms = PAUSE_SENTENCE_MS if pause_sentence_ms is None else float(pause_sentence_ms)
        self.last_dropped = []           # tolerant mode: what the front end had to drop, and why
        self._peak_seen = 0.0            # join: loudest piece peak of the CURRENT request
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(model_path, so, providers=[provider])
        self._out_names = [o.name for o in self.session.get_outputs()]
        # P4: the new graph declares a 4th input `noise`; the v1.0 graph does not and draws its own.
        # One code path, decided by the artifact, so old and new artifacts both run through this class.
        self._noise_in = any(i.name == "noise" for i in self.session.get_inputs())
        self._g2p = {}

    @classmethod
    def phonemize_only(cls, config_path="data/config_zh.json"):
        """Config + G2P only, NO onnxruntime session -- for the G4 G2P parity gate.

        Deploy-time G2P has to match the G2P that produced the distillation corpus character for
        character (plan risk "风9": a mismatch took WER from 2% to 31%), and that parity can be
        checked without a graph, because everything `phonemize()` touches is the config plus
        misaki: `vocab` / `voices` / `languages` / `_g2p`. `session` and `_out_names` stay unset, so
        synthesis methods are unusable on such an instance -- by design (see scripts/g2p_consistency.py).
        `__init__` is deliberately left untouched, so nothing about the deployment path changes.
        """
        self = cls.__new__(cls)
        cfg = json.load(open(config_path, encoding="utf-8"))
        self.vocab = cfg["vocab"]
        self.voices = cfg["voices"]
        self.languages = cfg.get("languages", {})
        self.sample_rate = cfg.get("sample_rate", SAMPLE_RATE)
        self.join = JOIN
        self.tolerant = TOLERANT
        self.edge_head_keep_ms = EDGE_HEAD_KEEP_MS
        self.edge_tail_keep_ms = EDGE_TAIL_KEEP_MS
        self.pause_seam_ms = PAUSE_SEAM_MS
        self.pause_sentence_ms = PAUSE_SENTENCE_MS
        self.last_dropped = []
        self._peak_seen = 0.0
        self._g2p = {}
        return self

    # ---------------------------------------------------------------- G2P
    # English front-end policy: the spacy-based G2P (misaki.en imports spacy, which pulls in
    # torch) is ONLY needed when English actually appears. For pure-Chinese sessions the caller
    # used to pay ~330 MB RSS and an extra ~4 s for a front-end it never uses. Keep the exact
    # same code path, but build it on first use (lazy), not at import/`g2p()` time.
    # PARADEE_ZH_EN_BACKEND: "spacy" (default) | "espeak" (experiments; espeak-only English G2P
    #   via espeakng-loader, torch never enters the process; phonemes for full sentences match
    #   the spacy path, but single weak-form words such as "a"/"I" may differ -- see
    #   .tmp/bench/lever2/espeak_probe.out and reference/research/runtime-slimming-plan.md §4).
    def _make_en_callable(self):
        backend = os.environ.get("PARADEE_ZH_EN_BACKEND", "spacy")
        if backend == "espeak":
            from misaki import espeak

            class _Tok:
                """Minimal MToken-alike: EspeakFallback reads token.text."""
                def __init__(self, t):
                    self.text = t

            def call(t):
                holder = getattr(self, "_en_backend", None)
                if holder is None:
                    self._en_backend = holder = espeak.EspeakFallback(british=False)
                ps, _rating = holder(_Tok(t))
                return ps or ""
            return call
        # spacy backend (v1.2 behavior), built on first use
        def call(t):
            holder = getattr(self, "_en_backend", None)
            if holder is None:
                from misaki import en, espeak
                self._en_backend = holder = en.G2P(
                    trf=False, british=False,
                    fallback=espeak.EspeakFallback(british=False), unk="")
            return holder(t)[0]
        return call

    def _reduce_large_pinyin(self):
        """C2 (opt-in): swap pypinyin's 411,957-phrase disambiguation table for the
        corpus-derived subset (28,306 entries; every phrase that actually occurs in
        `data/sents/{zh,cs}.json`). Saves ~200 MB RSS and ~10 s at build.

        The reduced table is BYTE-IDENTICAL for all text covered by the corpus (it is a
        strict superset of what the corpus can trigger). It is NOT identical in general:
        out-of-corpus polyphones fall back to pypinyin's single-character defaults
        (usually worse). Enable only knowingly; see reference/research/runtime-slimming-plan.md §4 (C2).
        Controlled by PARADEE_ZH_REDUCED_PINYIN=1. Data file: scripts/large_pinyin_corpus.json
        (regenerate with .tmp/bench/lever2/prune_large_pinyin4.py).
        """
        os.environ["PARADEE_ZH_REDUCED_PINYIN"] = "0"  # don't recurse if misaki reimports us
        here = os.path.dirname(os.path.abspath(__file__))
        pruned_path = os.path.join(here, "large_pinyin_corpus.json")
        if not os.path.exists(pruned_path):
            pruned_path = os.path.join(here, "..", "data", "large_pinyin_corpus.json")
        with open(pruned_path, encoding="utf-8") as f:
            pruned = json.load(f)
        import importlib, sys as _sys, types
        shim = types.ModuleType("pypinyin_dict.phrase_pinyin_data.large_pinyin")
        shim.phrases_dict = pruned

        def load():
            from pypinyin import load_phrases_dict
            load_phrases_dict(pruned)
        shim.load = load
        _sys.modules["pypinyin_dict.phrase_pinyin_data.large_pinyin"] = shim
        importlib.invalidate_caches()

    def g2p(self, voice):
        lang = self.voice_lang(voice)
        if lang not in self._g2p:
            if lang == "zh":
                if os.environ.get("PARADEE_ZH_REDUCED_PINYIN") == "1":
                    self._reduce_large_pinyin()
                from misaki import zh
                self._g2p[lang] = zh.ZHG2P(version="1.1", en_callable=self._make_en_callable())
                # OPT-IN reading revision (R8 Tier 1, default OFF): fix pypinyin's single-character
                # default for 为 (wei4 -> wei2; the copula "X 为 Y" is the dominant case in Chinese).
                # Must run AFTER construction -- `ZHFrontend.__init__` calls `large_pinyin.load()`,
                # which would overwrite the patches (see scripts/g2p_reading.py).
                if os.environ.get("PARADEE_ZH_READING_REV") == "1":
                    import g2p_reading
                    # enable() = install the pronoun-aware frontend FIRST (its __init__ reloads
                    # large_pinyin), THEN patch the dictionaries. Doing it the other way round lets
                    # the reload overwrite 为着/更为 (measured).
                    g2p_reading.enable(self._g2p[lang])
                    self.reading_rev = True
                    # B1 layer (scripts/g2p_b1.py): tone_sandhi over-neutralisation + a few POS
                    # defaults + the 18-entry phrase supplement. Must also run AFTER construction and
                    # must wrap the front end (not subclass it), for the same large_pinyin.load()
                    # reason. DEFAULT OFF on purpose: the shipped 24,022-row corpus was generated
                    # without it, and g2p_consistency's shard cross-check compares the stored corpus
                    # with the CURRENT G2P (a default-on layer would make that check fail by design).
                    # v1.1.1 therefore turns it on with PARADEE_ZH_READING_REV=1 PARADEE_B1=1 (both
                    # sides -- runtime AND corpus generator -- read the same flag); the v1.2 corpus
                    # rebuild is what lets this become the default.
                    import g2p_b1
                    if g2p_b1.enabled():
                        g2p_b1.install(self._g2p[lang])
                        self.b1 = True
            else:
                # English voice: build the English G2P eagerly (it is the language), preserving
                # previous behavior exactly.
                from misaki import en, espeak
                self._g2p[lang] = en.G2P(trf=False, british=str(lang).endswith("gb"),
                                         fallback=espeak.EspeakFallback(british=str(lang).endswith("gb")), unk="")
        return self._g2p[lang]

    def resolve_voice(self, voice):
        """Accept a voice name or a logical language tag.

        'zh' / 'cs' -> the package's Mandarin voice, 'en' -> its English voice, so deployment code
        never has to hardcode a teacher voice name (AGENTS.md #7: a renamed voice must not require
        an app change). An unknown name still raises instead of silently falling back to row 0.
        """
        if voice in self.voices:
            return voice
        if not voice:
            raise ValueError(f"empty voice; this model has {self.voices}")
        want = "zh" if voice == "cs" else str(voice)
        for v in self.voices:
            tag = str(self.languages.get(v, "")).lower()
            if tag.startswith(want) or (want == "zh" and tag == "z"):
                return v
        raise ValueError(f"no voice {voice!r}; this model has {self.voices} "
                         f"(languages {self.languages})")

    def voice_lang(self, voice):
        voice = self.resolve_voice(voice)
        if voice not in self.voices:
            raise ValueError(f"no voice {voice!r}; this model has {self.voices}")
        tag = self.languages.get(voice, "")
        if tag.startswith("zh") or tag == "z":
            return "zh"
        if tag.startswith("en"):
            return "en-gb" if "gb" in tag else "en-us"
        return tag or "en-us"

    def phonemize(self, text, voice):
        """(phonemes, tokens). Strict (default) raises OOVError; tolerant repairs and records.

        Strict stays the default because a silently dropped word is an inaudible hole (AGENTS.md #2).
        Tolerant is for product surfaces where "no audio at all" is worse than "one word missing":
        it strips what the model cannot read (`sanitize_text`) and then removes the characters that
        produced out-of-vocabulary phonemes, one round at a time, recording each drop in
        `self.last_dropped` and warning once. A sentence that is still broken afterwards becomes ""
        (the caller skips it) instead of a traceback.
        """
        voice = self.resolve_voice(voice)
        lang = self.voice_lang(voice)
        self.last_dropped = []
        if self.tolerant:
            text = strip_links(text, self.last_dropped)      # URLs first: normalize must not see them
        g2p = self.g2p(voice)
        norm = normalize_text(text, lang)
        # `stream()` splits on newlines, but a DIRECT `phonemize("第一行\n第二行")` used to raise OOV for
        # the literal '\n' token. Treat any non-space whitespace as a plain word gap: that is what the
        # G2P wants, and it cannot change text that has no newline/tab/full-width space in it.
        norm = _ODD_WS.sub(" ", norm)
        if self.tolerant:
            norm = strip_unreadable(norm, self.last_dropped)  # only what survived the rewrites
        ps, tokens = g2p(norm)
        if not self.tolerant:
            self.assert_vocab(ps, text)
            return ps, tokens
        return self._repair_oov(norm, g2p, ps, tokens)

    def _repair_oov(self, norm, g2p, ps, tokens, max_rounds=3):
        """Tolerant mode: drop the characters behind out-of-vocabulary phonemes. Never silent.

        A character is an offender only if removing it *in context* removes out-of-vocabulary
        phonemes. Testing it in isolation is wrong: "￥" alone cannot be read (the currency rule
        needs the digits that follow it), but in "价格 ￥99" it was already rewritten to "99元" —
        dropping it would delete a word that the front end reads correctly. The count test keeps
        only the characters that actually leak.
        """
        def bad_count(s):
            cps, _t = g2p(s)
            return sum(1 for c in cps if c not in self.vocab)
        bad = {c for c in ps if c not in self.vocab}
        for _ in range(max_rounds):
            if not bad:
                return ps, tokens
            worst = bad_count(norm)
            offenders = []
            chars = list(dict.fromkeys(norm))
            # Symbols first, everything else only if that finds nothing: a normal sentence with one
            # stray slash then costs a handful of G2P calls, not one per unique character.
            def probe(cands):
                for c in cands:
                    trial = norm.replace(c, "")
                    if trial != norm and bad_count(trial) < worst:
                        offenders.append(c)
            odd = [c for c in chars if not c.isspace() and not (c.isascii() and c.isalnum())
                   and not ("\u4e00" <= c <= "\u9fff")]
            probe(odd)
            if not offenders:
                probe([c for c in chars if c not in odd and not c.isspace()])
            if not offenders:
                break
            for c in offenders:
                norm = norm.replace(c, "")
            note = {"kind": "oov_phoneme", "text": "".join(offenders),
                    "why": f"phonemes {sorted(bad)!r} are not in the vocabulary; dropped"}
            self.last_dropped.append(note)
            warnings.warn(f"tolerant front end: dropped {note['text']!r} -- {note['why']}")
            ps, tokens = g2p(norm)
            bad = {c for c in ps if c not in self.vocab}
        if not bad:
            return ps, tokens
        note = {"kind": "sentence", "text": norm.strip()[:80],
                "why": f"still OOV ({sorted(bad)!r}) after repair; whole sentence dropped"}
        self.last_dropped.append(note)
        warnings.warn(f"tolerant front end: {note['why']}")
        return "", tokens

    def assert_vocab(self, ps, text=""):
        bad = sorted({c for c in ps if c not in self.vocab})
        if bad:
            raise OOVError(
                f"phonemes {bad!r} are not in the vocabulary (text={text!r}, ps={ps!r}). "
                "This would be a silent hole in the audio; fix the G2P/front end instead, or set "
                "PARADEE_ZH_TOLERANT=1 to drop the characters behind these phonemes (recorded in "
                "`last_dropped`) instead of raising.")

    # ------------------------------------------------------------- synthesis
    def _chunks(self, sentence, voice):
        ps, tokens = self.phonemize(sentence, voice)
        for chunk in self._split(ps):
            yield chunk, tokens

    @staticmethod
    def _split(ps):
        """Cut a phoneme string into <= MAX_PHONEMES pieces without breaking a syllable."""
        while len(ps) > MAX_PHONEMES:
            cut = ps.rfind(" ", 0, MAX_PHONEMES)          # a word boundary if there is one
            if cut < MAX_PHONEMES // 3:
                cut = ps.rfind("/", 0, MAX_PHONEMES)      # Mandarin word separator
            if cut < MAX_PHONEMES // 3:
                cut = MAX_PHONEMES                        # last resort: hard cut
            yield ps[:cut]
            ps = ps[cut:].lstrip(" /")
        if ps:
            yield ps

    def _run(self, phonemes, speed, voice):
        voice = self.resolve_voice(voice)
        ids = [0] + [self.vocab[c] for c in phonemes] + [0]
        feed = {"input_ids": np.array([ids], dtype=np.int64),
                "speed": np.array([speed], dtype=np.float32)}
        voice_row = self.voices.index(voice) if voice in self.voices else 0
        if len(self.voices) > 1:
            feed["voice"] = np.array([voice_row], dtype=np.int64)
        if getattr(self, "_noise_in", False):
            feed["noise"] = excitation_noise(phonemes, voice_row, speed, len(ids))
        out = self.session.run(None, feed)
        wave = out[0][0]
        durs = out[1].reshape(-1).astype(np.int64) if len(out) > 1 else None
        if "noise" in feed and durs is not None and int(durs.sum()) * FRAME_HOP > feed["noise"].shape[1]:
            global _warned_short_noise
            if not _warned_short_noise:
                _warned_short_noise = True
                warnings.warn(f"noise buffer short ({feed['noise'].shape[1]} samples for "
                              f"{int(durs.sum()) * FRAME_HOP} needed): the graph tiled it. Deterministic, "
                              f"but raise NOISE_FRAMES_PER_TOKEN if this happens in production.")
        if durs is not None:
            assert int(durs.sum()) * FRAME_HOP == len(wave), \
                f"duration/audio mismatch: {int(durs.sum())} frames vs {len(wave)} samples"
        return wave, durs, ids

    def _join_piece(self, wave, is_first, is_last, last_of_sentence):
        """Trim a piece's INNER edges and append its pause. Returns (kept, head_cut_samples).

        The first piece's head and the last piece's tail are never touched: a standalone utterance
        keeps its natural onset and tail (P2 measured that trimming those costs UTMOS; we only pay
        the trim where the silence would be duplicated -- at a junction).
        `self._peak_seen` carries the loudest piece peak of THIS request, because a quiet sentence's
        tail is inaudible relative to its louder neighbour even when it is above its own threshold.
        """
        peak = float(np.abs(wave).max()) if len(wave) else 0.0
        ref = max(peak, self._peak_seen)
        self._peak_seen = ref
        if is_first and is_last:
            return wave, 0
        sr = self.sample_rate
        keep_head = None if is_first else round(self.edge_head_keep_ms * sr / 1000.0)
        keep_tail = None if is_last else round(self.edge_tail_keep_ms * sr / 1000.0)
        kept, head_cut = trim_piece(wave, keep_head, keep_tail, sample_rate=sr,
                                    ref_peak=ref or None)
        if is_last:
            return kept, head_cut
        ms = self.pause_sentence_ms if last_of_sentence else self.pause_seam_ms
        n = int(round(ms * sr / 1000.0))
        if n > 0:
            kept = np.concatenate([kept, np.zeros(n, dtype=kept.dtype)])
        return kept, head_cut

    def __call__(self, text, voice=None, speed=1.0):
        parts = [w for _, w in self.stream(text, voice, speed)]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)

    def stream(self, text, voice=None, speed=1.0):
        """Yield (segment_text, waveform) per sentence (and per <=MAX_PHONEMES chunk).

        Why this exists: the graph is not streaming, so `__call__` returns only after the WHOLE input is
        synthesised. On a 25.8 s paragraph that is ~697 ms of silence before the first sample; a 60 s one
        is ~1.67 s. Yielding per sentence brings time-to-first-audio down to the first sentence's own
        cost (~327 ms / ~172 ms measured), and the total duration only grows 1-2 % because the per-call
        fixed cost is <10 ms and each token costs 0.42 ms
        (numbers: reference/research/runtime-contract-audit.md section 4).

        v1.2.1: every NON-final piece is returned with its inner edges trimmed and its pause already
        appended, so a client that simply concatenates (or queues) the yields hears the same gaps as
        `__call__` -- an intra-sentence seam of EDGE_TAIL+EDGE_HEAD+PAUSE_SEAM ms and a sentence gap
        of EDGE_TAIL+EDGE_HEAD+PAUSE_SENTENCE ms, instead of whatever silence the model happened to
        emit (measured 870 ms / 755-935 ms). Set PARADEE_ZH_JOIN=0 or join=False for v1.2 behaviour.

        The concatenation of this generator is byte-for-byte the same audio `__call__` returns, and with
        the P4 graph both are byte-for-byte reproducible (v1.0 artifacts still have the old
        `RandomNormalLike` excitation: max|dw| ~0.12-0.24 between any two calls).
        """
        voice = self.resolve_voice(voice or self.voices[0])
        self._peak_seen = 0.0
        sentences = self._sentences(text or "")
        n_sent = len(sentences)
        for si, sentence in enumerate(sentences):
            ps = self.phonemize(sentence, voice)[0]
            if not ps:                       # tolerant mode dropped the whole sentence
                continue
            chunks = list(self._split(ps))
            for ci, chunk in enumerate(chunks):
                wave = self._run(chunk, speed, voice)[0]
                if self.join:
                    wave, _ = self._join_piece(wave, si == 0 and ci == 0,
                                               si == n_sent - 1 and ci == len(chunks) - 1,
                                               ci == len(chunks) - 1)
                yield sentence, wave

    def synth_phonemes(self, phonemes, voice=None, speed=1.0):
        """Waveform for an already-phonemised string. Used by the golden check to feed the SAME phonemes
        to every voice row: that is the only way to test "does voice=k really select style row k"
        without the G2P language getting in the way (Chinese text through an English G2P is empty)."""
        voice = self.resolve_voice(voice or self.voices[0])
        self._peak_seen = 0.0
        self.assert_vocab(phonemes)
        chunks = list(self._split(phonemes))
        parts = []
        for i, ps in enumerate(chunks):
            wave = self._run(ps, speed, voice)[0]
            if self.join:
                wave, _ = self._join_piece(wave, i == 0, i == len(chunks) - 1, i == len(chunks) - 1)
            parts.append(wave)
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)

    def with_timestamps(self, text, voice=None, speed=1.0):
        """(waveform, [(text, start, end)]) -- English is word-accurate (misaki tokens), Mandarin is
        per-character approximate because ZHG2P returns no per-word tokens.

        v1.2.1: the waveform is joined exactly as `__call__`/`stream` returns it, and the word times are
        shifted by the samples that the join discarded in front of that piece, so the times still point
        at the same audio.
        """
        voice = self.resolve_voice(voice or self.voices[0])
        lang = self.voice_lang(voice)
        parts, words, offset = [], [], 0.0
        self._peak_seen = 0.0
        sentences = self._sentences(text)
        n_sent = len(sentences)
        for si, sentence in enumerate(sentences):
            ps, tokens = self.phonemize(sentence, voice)
            if not ps:                       # tolerant mode dropped the whole sentence
                continue
            chunk_ps = list(self._split(ps))
            per_chunk = None
            if tokens is not None:      # English: tokens carry their own phoneme strings
                per_chunk = list(self._token_chunks(tokens))
            for i, cp in enumerate(chunk_ps):
                wave, durs, _ = self._run(cp, speed, voice)
                lead = 0
                if self.join:
                    wave, lead = self._join_piece(wave, si == 0 and i == 0,
                                                  si == n_sent - 1 and i == len(chunk_ps) - 1,
                                                  i == len(chunk_ps) - 1)
                shift = offset - lead / self.sample_rate
                if durs is not None:
                    if lang == "zh":
                        words += self._zh_words(sentence, cp, durs, shift, language=lang)
                    elif per_chunk and i < len(per_chunk):
                        words += [(w, shift + s, shift + e)
                                  for w, s, e in self._word_times(per_chunk[i], durs)]
                offset += len(wave) / self.sample_rate
                parts.append(wave)
        return (np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)), words

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _sentences(text):
        return split_sentences(text)

    @staticmethod
    def _token_chunks(tokens):
        chunk = []
        for t in tokens:
            if chunk and len("".join(x.phonemes for x in chunk + [t])) > MAX_PHONEMES:
                yield chunk
                chunk = []
            chunk.append(t)
        if chunk:
            yield chunk

    @staticmethod
    def _word_times(tokens, durs):
        """Kokoro's half-frame bookkeeping, with the pad tokens at both ends accounted for."""
        if len(durs) < 3:
            return []
        out, i, left = [], 1, 2 * max(0, int(durs[0]) - 3)
        right = left
        for t in tokens:
            if i >= len(durs) - 1:
                break
            n = len(t.phonemes or "")
            if not n:
                if t.whitespace and i + 1 < len(durs):
                    i += 1
                    left = right = right + int(durs[i])
                    i += 1
                continue
            j = i + n
            if j >= len(durs):
                break
            start = left / 80.0                      # upstream join_timestamps: start BEFORE the update
            space = int(durs[j]) if t.whitespace and j < len(durs) else 0
            left = right + 2 * int(durs[i:j].sum()) + space
            right = left + space
            if any(c.isalnum() for c in t.text):
                out.append((t.text, start, left / 80.0))
            i = j + (1 if t.whitespace else 0)
        return out

    @staticmethod
    def _zh_words(sentence, phonemes, durs, offset, language="zh"):
        """Approximate Mandarin timing: split the sentence into characters and give each the share of
        the chunk's voiced frames proportional to its phoneme count. Punctuation gets no time."""
        chars = [c for c in sentence if c.strip()]
        if not chars:
            return []
        n = len(durs)
        # every token has at least one frame; the tokens that are not voices are punctuation and pads
        core = durs[1:-1] if n > 2 else durs
        total = float(core.sum()) or 1.0
        per = total / max(len(chars), 1)
        step = 600 / 24000  # one frame in seconds
        return [(c, offset + k * per * step, offset + (k + 1) * per * step) for k, c in enumerate(chars)]

# --------------------------------------------------------------------------------------------
# Self-test: torch-free, model-free, front-end-only. Run by CI and by users who want a 2-second
# sanity check before installing the 8 MB graph:
#     python scripts/paradee_zh.py --selftest
# It covers the pieces that regressions actually hit (normalisation gating, sentence split,
# junction trim, noise determinism), not the neural path (self_check.py in the release does that).
# --------------------------------------------------------------------------------------------
def _selftest():
    import sys as _sys

    fails = []

    def check(name, cond, detail=""):
        if cond:
            print(f"ok   {name}")
        else:
            fails.append(name)
            print(f"FAIL {name} {detail}")

    # 1. normalisation is language-gated: every rewrite emits Mandarin, so English must be untouched
    en = "It costs $31 million and covers 2013 - 2015."
    check("normalize en untouched", normalize_text(en, "en") == en)
    zh = normalize_text("订单 1,280 元，2024-03-05 生效。", "zh")
    check("normalize zh removes thousands separator", "," not in zh, zh)
    check("normalize zh rewrites ISO date", "年" in zh and "-" not in zh.replace("负", ""), zh)
    check("normalize zh currency symbol", normalize_text("价格 ￥99", "zh").endswith("元") or "元" in normalize_text("价格 ￥99", "zh"))

    # 2. a decimal point is not a sentence end
    sents = split_sentences("圆周率约等于 3.14。下一句。")
    check("decimal is not a sentence break", len(sents) == 2 and "3.14" in sents[0], sents)

    # 3. junction trim only touches silence: speech samples survive
    sr = SAMPLE_RATE
    silence = np.zeros(int(0.5 * sr), dtype=np.float32)
    t = np.arange(int(0.4 * sr), dtype=np.float32) / sr
    speech = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    piece = np.concatenate([silence, speech, silence])
    kept, head_cut = trim_piece(piece, round(0.08 * sr), round(0.08 * sr), sample_rate=sr)
    check("trim shortens both sides", len(kept) < len(piece), f"{len(kept)} vs {len(piece)}")
    check("trim keeps the speech", np.array_equal(kept, piece[head_cut:head_cut + len(kept)]))
    check("trim removes the leading silence", abs(float(np.abs(kept[:10]).max())) < 1e-3)

    # 4. excitation noise: deterministic per request, different per seed
    a = excitation_noise("ㄋㄧ2", 0, 1.0, 12)
    b = excitation_noise("ㄋㄧ2", 0, 1.0, 12)
    c = excitation_noise("ㄋㄧ2", 0, 1.0, 12, seed=7)
    check("noise deterministic", np.array_equal(a, b))
    check("noise seed changes waveform", not np.array_equal(a, c))
    check("noise is standard normal", abs(float(a.mean())) < 0.2 and abs(float(a.std()) - 1.0) < 0.1)

    if fails:
        print(f"SELFTEST FAIL ({len(fails)}): {', '.join(fails)}")
        return 1
    print("SELFTEST PASS")
    return 0


if __name__ == "__main__":
    import sys as _sys
    if "--selftest" in _sys.argv:
        _sys.exit(_selftest())
    print("usage: python paradee_zh.py --selftest   (see release/self_check.py for the full check)")
    _sys.exit(2)

