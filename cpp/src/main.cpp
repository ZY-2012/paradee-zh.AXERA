// Paradee-zh 8M AX650 C++ runtime (hybrid): text/phonemes -> 24 kHz WAV.
//
//   A/B1 + decoder-only : ONNX Runtime CPU (dynamic length, exact)
//   head (82% of C)     : AX650 NPU3, fixed H=512/1024 + tail copy
//
// The text front end (G2P) is the only Python part (misaki/pypinyin); all
// acoustic inference below is C++.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <unistd.h>

#include "audio.hpp"
#include "ax_runner.hpp"
#include "ort_runner.hpp"
#include "paradee_config.h"

using namespace paradee;

namespace {

struct Args {
    std::string root = ".";
    std::string models;
    std::string text;
    std::string phonemes;
    std::string voice = "zh";
    std::string out = "out.wav";
    std::string python = "python3";
    std::string noise_file;
    std::string dump_dir;
    std::string decoder;
    float speed = 1.0f;
    int threads = 4;
    bool verbose = false;
};

static std::string exe_dir() {
    char buf[4096];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return ".";
    buf[n] = 0;
    std::string s(buf);
    auto p = s.find_last_of('/');
    return p == std::string::npos ? "." : s.substr(0, p);
}

static std::vector<uint32_t> utf8_cp(const std::string& s) {
    std::vector<uint32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = s[i];
        uint32_t cp = 0;
        int n = 0;
        if (c < 0x80) { cp = c; n = 1; }
        else if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; n = 2; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; n = 3; }
        else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; n = 4; }
        else { ++i; continue; }
        if (i + n > s.size()) break;
        for (int k = 1; k < n; ++k) cp = (cp << 6) | (s[i + k] & 0x3F);
        out.push_back(cp);
        i += n;
    }
    return out;
}

static bool map_ids(const std::string& phonemes, std::vector<int64_t>& ids, std::string& err) {
    ids.clear();
    ids.push_back(0);
    for (uint32_t cp : utf8_cp(phonemes)) {
        int id = vocab_id(cp);
        if (id < 0) {
            char b[64];
            std::snprintf(b, sizeof(b), "U+%04X", cp);
            err = "phoneme not in vocab: " + std::string(b);
            return false;
        }
        ids.push_back(id);
    }
    ids.push_back(0);
    return true;
}

static std::string run_capture(const std::string& cmd, int& rc) {
    rc = -1;
    FILE* p = popen(cmd.c_str(), "r");
    if (!p) return {};
    std::string out;
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), p)) > 0) out.append(buf, n);
    rc = pclose(p);
    return out;
}

static std::string phonemize(const Args& a, const std::string& text, int& rc) {
    char tmpl[] = "/tmp/paradee_text_XXXXXX";
    int fd = mkstemp(tmpl);
    if (fd < 0) { rc = -1; return {}; }
    FILE* f = fdopen(fd, "wb");
    fwrite(text.data(), 1, text.size(), f);
    fclose(f);
    const std::string script = a.root + "/python/text2phonemes.py";
    const std::string pylib = a.root + "/python/pylib";
    const std::string cfg = a.models + "/config.json";
    std::string cmd = "PYTHONPATH='" + a.root + "/python:" + pylib + "' ";
    if (!getenv("PARADEE_ZH_EN_BACKEND")) cmd += "PARADEE_ZH_EN_BACKEND=espeak ";
    cmd += "'" + a.python + "' '" + script + "' --text-file '" + tmpl + "' --voice '" +
           a.voice + "' --config '" + cfg + "' 2>/dev/null";
    std::string out = run_capture(cmd, rc);
    unlink(tmpl);
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
    return out;
}

// Adaptive text chunking.
//   split at sentence/clause punctuation
//   estimate frames from phoneme bytes + sentence count (no extra forward)
//   greedily merge adjacent units while estimated frames <= budget
//   split a single over-budget unit at phonological word boundaries
// The budget stays below the H=512 limit (S<=256), avoiding H=1024 tail
// padding at the final syllable of long utterances.
static std::vector<std::string> split_phonemes(const std::string& ps, double budget = 250.0) {
    auto trim = [](const std::string& in) {
        size_t b = in.find_first_not_of(" /");
        size_t e = in.find_last_not_of(" /");
        return b == std::string::npos ? std::string() : in.substr(b, e - b + 1);
    };
    auto is_punct = [](char c) {
        return c == '.' || c == '?' || c == '!' || c == ',' || c == ';' || c == ':';
    };
    auto is_sentence_end = [](char c) {
        return c == '.' || c == '?' || c == '!';
    };
    auto est_frames = [&](const std::string& s) {
        size_t sentences = 0;
        for (char c : s) if (is_sentence_end(c)) ++sentences;
        // Calibrated from board samples: long sentence ~1.4 frames/byte,
        // short sentences have extra per-sentence overhead.
        return 1.5 * static_cast<double>(s.size()) + 20.0 * static_cast<double>(sentences);
    };

    // 1) atomic units at punctuation
    std::vector<std::string> units;
    size_t start = 0;
    for (size_t i = 0; i < ps.size(); ++i) {
        if (is_punct(ps[i]) && (i + 1 == ps.size() || ps[i + 1] == ' ' || ps[i + 1] == '/')) {
            std::string part = trim(ps.substr(start, i + 1 - start));
            if (!part.empty()) units.push_back(std::move(part));
            start = i + 1;
            while (start < ps.size() && (ps[start] == ' ' || ps[start] == '/')) ++start;
        }
    }
    if (start < ps.size()) {
        std::string part = trim(ps.substr(start));
        if (!part.empty()) units.push_back(std::move(part));
    }

    // 2) split a single unit that is over budget at spaces/slashes.
    auto split_unit = [&](const std::string& unit) {
        std::vector<std::string> parts;
        std::string rest = unit;
        while (est_frames(rest) > budget) {
            size_t sentences = 0;
            for (char c : rest) if (is_sentence_end(c)) ++sentences;
            double avail = budget - 20.0 * static_cast<double>(sentences);
            if (avail < 40.0) avail = 40.0;
            size_t target = static_cast<size_t>(avail / 1.5);
            target = std::max<size_t>(32, std::min(target, rest.size() - 1));
            size_t cut = std::string::npos;
            for (size_t j = target; j > 0; --j) {
                if (rest[j] == ' ' || rest[j] == '/') { cut = j; break; }
            }
            if (cut == std::string::npos) {
                for (size_t j = target; j < rest.size(); ++j) {
                    if (rest[j] == ' ' || rest[j] == '/') { cut = j; break; }
                }
            }
            bool at_sep = true;
            if (cut == std::string::npos || cut == 0) {
                cut = target;
                at_sep = false;
                while (cut > 0 && (static_cast<unsigned char>(rest[cut]) & 0xC0) == 0x80) --cut;
            }
            if (cut == 0 || cut >= rest.size()) break;
            std::string head = trim(rest.substr(0, cut));
            std::string tail = trim(rest.substr(cut + (at_sep ? 1 : 0)));
            if (head.empty() || tail.empty()) break;
            parts.push_back(std::move(head));
            rest = std::move(tail);
        }
        if (!rest.empty()) parts.push_back(std::move(rest));
        return parts;
    };

    // 3) greedy merge adjacent units under the budget
    std::vector<std::string> out;
    std::string cur;
    for (const auto& unit : units) {
        auto parts = split_unit(unit);
        for (const auto& part : parts) {
            if (cur.empty()) {
                cur = part;
            } else {
                std::string cand = cur + " " + part;
                if (est_frames(cand) <= budget) {
                    cur = std::move(cand);
                } else {
                    out.push_back(std::move(cur));
                    cur = part;
                }
            }
        }
    }
    if (!cur.empty()) out.push_back(std::move(cur));
    return out;
}

class Synth {
public:
    bool init(const Args& a) {
        models_ = a.models; noise_file_ = a.noise_file; dump_dir_ = a.dump_dir;
        // subA benefits from 8 threads on the 8-core A55; B1/decoder are best at 4.
        if (!A_.load(a.models + "/subA.onnx", std::max(a.threads, 8))) return false;
        if (!B1_.load(a.models + "/subB1.onnx", a.threads)) return false;
        const std::string dec_path = a.decoder.empty() ? a.models + "/decoder_only.onnx" : a.decoder;
        if (!dec_.load(dec_path, a.threads)) return false;
        if (!head512_.load(a.models + "/head_h512.axmodel")) return false;
        { std::ifstream f(a.models + "/head_h1024.axmodel"); if (f.good()) { f.close(); if (!head1024_.load(a.models + "/head_h1024.axmodel")) return false; } }
        threads_ = a.threads;
        verbose_ = a.verbose;
        return true;
    }

    bool run(const std::string& phonemes, const std::string& voice, float speed,
             std::vector<float>& wave) {
        wave.clear();
        int row = voice_row(voice);
        std::vector<int64_t> ids;
        std::string err;
        if (!map_ids(phonemes, ids, err)) {
            std::fprintf(stderr, "map_ids: %s\n", err.c_str());
            return false;
        }
        const int T = static_cast<int>(ids.size());
        std::vector<OrtInput> ain(3);
        ain[0].name = "input_ids"; ain[0].shape = {1, ids.size()}; ain[0].i = ids;
        ain[1].name = "speed"; ain[1].shape = {1}; ain[1].f = {speed};
        ain[2].name = "voice"; ain[2].shape = {1}; ain[2].i = {row};
        auto t_a0 = std::chrono::steady_clock::now();
        std::vector<OrtOutput> aout;
        if (!A_.run(ain, aout)) return false;
        auto t_a1 = std::chrono::steady_clock::now();
        auto* dur = OrtEngine::find(aout, "durations");
        auto* f224 = OrtEngine::find(aout, "/Concat_4_output_0");
        auto* f512 = OrtEngine::find(aout, "/Transpose_10_output_0");
        if (!dur || !f224 || !f512) { std::fprintf(stderr, "subA outputs missing\n"); return false; }
        int S = 0;
        for (int64_t d : dur->i) S += static_cast<int>(d);
        if (S <= 0) return false;
        if (2 * S > 1024) { std::fprintf(stderr, "chunk needs %d frames (>512)\n", S); return false; }
        std::vector<float> e224(static_cast<size_t>(224) * S);
        std::vector<float> e512(static_cast<size_t>(512) * S);
        if (!dump_dir_.empty()) {
            std::ofstream d1(dump_dir_ + "/ids.bin", std::ios::binary);
            d1.write(reinterpret_cast<const char*>(ids.data()), ids.size() * sizeof(int64_t));
            std::ofstream d2(dump_dir_ + "/dur.bin", std::ios::binary);
            d2.write(reinterpret_cast<const char*>(dur->i.data()), dur->i.size() * sizeof(int64_t));
            std::ofstream d3(dump_dir_ + "/f224.bin", std::ios::binary);
            d3.write(reinterpret_cast<const char*>(f224->f.data()), f224->f.size() * sizeof(float));
            std::ofstream d4(dump_dir_ + "/f512.bin", std::ios::binary);
            d4.write(reinterpret_cast<const char*>(f512->f.data()), f512->f.size() * sizeof(float));
        }
        for (int c = 0; c < 224; ++c) {
            int s = 0;
            for (int t = 0; t < T; ++t)
                for (int k = 0; k < dur->i[t]; ++k)
                    e224[static_cast<size_t>(c) * S + s++] = f224->f[static_cast<size_t>(c) * T + t];
        }
        for (int c = 0; c < 512; ++c) {
            int s = 0;
            for (int t = 0; t < T; ++t)
                for (int k = 0; k < dur->i[t]; ++k)
                    e512[static_cast<size_t>(c) * S + s++] = f512->f[static_cast<size_t>(c) * T + t];
        }
        if (!dump_dir_.empty()) {
            std::ofstream e1(dump_dir_ + "/e224.bin", std::ios::binary);
            e1.write(reinterpret_cast<const char*>(e224.data()), e224.size() * sizeof(float));
            std::ofstream e2(dump_dir_ + "/e512.bin", std::ios::binary);
            e2.write(reinterpret_cast<const char*>(e512.data()), e512.size() * sizeof(float));
        }
        std::vector<OrtInput> bin(3);
        bin[0].name = "/MatMul_output_0"; bin[0].shape = {1, 224, S}; bin[0].f = std::move(e224);
        bin[1].name = "/MatMul_1_output_0"; bin[1].shape = {1, 512, S}; bin[1].f = std::move(e512);
        bin[2].name = "voice"; bin[2].shape = {1}; bin[2].i = {row};
        auto t_b0 = std::chrono::steady_clock::now();
        std::vector<OrtOutput> bout;
        if (!B1_.run(bin, bout)) return false;
        auto t_b1 = std::chrono::steady_clock::now();
        auto* feat = OrtEngine::find(bout, "/Concat_5_output_0");
        auto* f0c = OrtEngine::find(bout, "/F0_conv/Conv_output_0");
        auto* nc = OrtEngine::find(bout, "/N_conv/Conv_output_0");
        auto* asr = OrtEngine::find(bout, "/asr_res/asr_res.0/Conv_output_0");
        auto* f0 = OrtEngine::find(bout, "/Squeeze_output_0");
        if (!feat || !f0c || !nc || !asr || !f0) { std::fprintf(stderr, "B1 outputs missing\n"); return false; }
        std::vector<OrtInput> din(5);
        din[0].name = "/Concat_5_output_0"; din[0].shape = {1, 514, S}; din[0].f = feat->f;
        din[1].name = "/F0_conv/Conv_output_0"; din[1].shape = {1, 1, S}; din[1].f = f0c->f;
        din[2].name = "/N_conv/Conv_output_0"; din[2].shape = {1, 1, S}; din[2].f = nc->f;
        din[3].name = "/asr_res/asr_res.0/Conv_output_0"; din[3].shape = {1, 64, S}; din[3].f = asr->f;
        din[4].name = "voice"; din[4].shape = {1}; din[4].i = {row};
        auto t_d0 = std::chrono::steady_clock::now();
        std::vector<OrtOutput> dout;
        if (!dec_.run(din, dout)) return false;
        auto t_d1 = std::chrono::steady_clock::now();
        auto* dec = OrtEngine::find(dout, "/decode.3/Mul_output_0");
        if (!dec) { std::fprintf(stderr, "decoder output missing\n"); return false; }
        if (!dump_dir_.empty()) {
            std::ofstream f(dump_dir_ + "/dec.bin", std::ios::binary);
            f.write(reinterpret_cast<const char*>(dec->f.data()), dec->f.size() * sizeof(float));
            std::ofstream g(dump_dir_ + "/f0.bin", std::ios::binary);
            g.write(reinterpret_cast<const char*>(f0->f.data()), f0->f.size() * sizeof(float));
            std::ofstream h(dump_dir_ + "/feat.bin", std::ios::binary);
            h.write(reinterpret_cast<const char*>(feat->f.data()), feat->f.size() * sizeof(float));
        }
        const int H = (2 * S <= 512) ? 512 : 1024;
        int M = std::max(0, std::min(40, (H - 2 * S) / 2));
        // dec: [1,128,2S] -> [1,128,H]
        std::vector<float> dH(static_cast<size_t>(128) * H, 0.f);
        for (int c = 0; c < 128; ++c) {
            const float* src = dec->f.data() + static_cast<size_t>(c) * 2 * S;
            float* dst = dH.data() + static_cast<size_t>(c) * H;
            std::memcpy(dst, src, static_cast<size_t>(2 * S) * sizeof(float));
            if (M > 0) {
                std::memcpy(dst + 2 * S, src + 2 * S - M, M * sizeof(float));
                int mid = H - 2 * S - 2 * M;
                for (int k = 0; k < mid; ++k) dst[2 * S + M + k] = src[2 * S - 1];
                std::memcpy(dst + H - M, src + 2 * S - M, M * sizeof(float));
            } else {
                for (int k = 2 * S; k < H; ++k) dst[k] = src[2 * S - 1];
            }
        }
        // f0: [1,2S] -> [1,H]
        std::vector<float> f0H(H, 0.f);
        std::memcpy(f0H.data(), f0->f.data(), static_cast<size_t>(2 * S) * sizeof(float));
        if (M > 0) {
            std::memcpy(f0H.data() + 2 * S, f0->f.data() + 2 * S - M, M * sizeof(float));
            int mid = H - 2 * S - 2 * M;
            for (int k = 0; k < mid; ++k) f0H[2 * S + M + k] = f0->f[2 * S - 1];
            std::memcpy(f0H.data() + H - M, f0->f.data() + 2 * S - M, M * sizeof(float));
        } else {
            for (int k = 2 * S; k < H; ++k) f0H[k] = f0->f[2 * S - 1];
        }
        // noise: 600*S valid, tail M*300, mid zero, end tail
        std::vector<float> nH(static_cast<size_t>(300) * H, 0.f);
        uint64_t seed = std::hash<std::string>{}(phonemes + "|" + voice + "|" +
                                                  std::to_string(static_cast<int>(speed * 1000)));
        std::mt19937_64 rng(seed ^ 0x9E3779B97F4A7C15ull);
        std::normal_distribution<float> nd(0.f, 1.f);
        if (!noise_file_.empty()) {
            FILE* nf = std::fopen(noise_file_.c_str(), "rb");
            if (!nf || std::fread(nH.data(), sizeof(float), static_cast<size_t>(S) * 600, nf) != static_cast<size_t>(S) * 600) {
                std::fprintf(stderr, "cannot read noise file %s (need %d floats)\n", noise_file_.c_str(), S * 600);
                return false;
            }
            std::fclose(nf);
        } else {
            for (int k = 0; k < S * 600; ++k) nH[k] = nd(rng);
        }
        if (M > 0) {
            std::memcpy(nH.data() + S * 600, nH.data() + (S - M) * 300, static_cast<size_t>(M) * 300 * sizeof(float));
            std::memcpy(nH.data() + H * 300 - M * 300, nH.data() + (S - M) * 300, static_cast<size_t>(M) * 300 * sizeof(float));
        }
        AxModel& head = (H == 512) ? head512_ : head1024_;
        if (!head.loaded()) { std::fprintf(stderr, "head_h%d not loaded\n", H); return false; }
        if (!head.set("dec", dH.data(), dH.size())) return false;
        if (!head.set("f0", f0H.data(), f0H.size())) return false;
        if (!head.set("noise", nH.data(), nH.size())) return false;
        auto t_h0 = std::chrono::steady_clock::now();
        if (!head.run()) return false;
        auto t_h1 = std::chrono::steady_clock::now();
        std::vector<float> hw(static_cast<size_t>(300) * H, 0.f);
        if (!head.get("waveform", hw.data(), hw.size())) return false;
        wave.assign(hw.begin(), hw.begin() + static_cast<size_t>(S) * 600);
        if (verbose_) {
            auto ms = [](auto a, auto b) {
                return std::chrono::duration<double, std::milli>(b - a).count();
            };
            std::fprintf(stderr,
                         "hybrid: T=%d S=%d H=%d M=%d | A %.1f ms B1 %.1f ms dec %.1f ms head %.1f ms\n",
                         T, S, H, M, ms(t_a0, t_a1), ms(t_b0, t_b1), ms(t_d0, t_d1),
                         ms(t_h0, t_h1));
        }
        return true;
    }

private:
    std::string models_;
    std::string noise_file_;
    std::string dump_dir_;
    int threads_ = 4;
    bool verbose_ = false;
    OrtEngine A_, B1_, dec_;
    AxModel head512_, head1024_;
};

}  // namespace

int main(int argc, char** argv) {
    Args a;
    a.root = exe_dir() + "/..";
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto val = [&](const char* name) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", name); std::exit(2); }
            return argv[++i];
        };
        if (k == "--root") a.root = val("--root");
        else if (k == "--models") a.models = val("--models");
        else if (k == "--text") a.text = val("--text");
        else if (k == "--phonemes") a.phonemes = val("--phonemes");
        else if (k == "--voice") a.voice = val("--voice");
        else if (k == "--speed") a.speed = std::stof(val("--speed"));
        else if (k == "--out") a.out = val("--out");
        else if (k == "--python") a.python = val("--python");
        else if (k == "--threads") a.threads = std::stoi(val("--threads"));
        else if (k == "--noise-file") a.noise_file = val("--noise-file");
        else if (k == "--dump-dir") a.dump_dir = val("--dump-dir");
        else if (k == "--decoder") a.decoder = val("--decoder");
        else if (k == "--verbose") a.verbose = true;
        else if (k == "-h" || k == "--help") {
            std::printf("usage: %s --text TEXT [--voice zh|en] [--out out.wav] [--models DIR] [--threads N] [--decoder PATH]\n"
                        "       %s --phonemes PHONEMES ...\n", argv[0], argv[0]);
            return 0;
        } else { std::fprintf(stderr, "unknown arg %s\n", k.c_str()); return 2; }
    }
    if (a.models.empty()) a.models = a.root + "/models";
    std::string ps = a.phonemes;
    if (ps.empty()) {
        if (a.text.empty()) { std::fprintf(stderr, "need --text or --phonemes\n"); return 2; }
        int rc = -1;
        ps = phonemize(a, a.text, rc);
        if (rc != 0 || ps.empty()) { std::fprintf(stderr, "G2P failed (rc=%d)\n", rc); return 1; }
    }
    Synth s;
    if (!s.init(a)) { std::fprintf(stderr, "model init failed\n"); return 1; }
    auto t0 = std::chrono::steady_clock::now();
    std::vector<float> out;
    auto pieces = split_phonemes(ps);
    for (size_t idx = 0; idx < pieces.size(); ++idx) {
        std::vector<float> w;
        if (!s.run(pieces[idx], a.voice, a.speed, w)) { std::fprintf(stderr, "synth failed\n"); return 1; }
        out.insert(out.end(), w.begin(), w.end());
        if (idx + 1 < pieces.size()) {
            const char last = pieces[idx].empty() ? '.' : pieces[idx].back();
            // sentence boundary keeps 100 ms; comma/word split uses 40 ms
            const bool sentence_end = (last == '.' || last == '?' || last == '!');
            out.insert(out.end(), sentence_end ? 2400 : 960, 0.f);
        }
    }
    if (out.empty()) { std::fprintf(stderr, "empty audio\n"); return 1; }
    if (!write_wav(a.out, out, SAMPLE_RATE)) { std::fprintf(stderr, "write wav failed\n"); return 1; }
    auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    double audio = static_cast<double>(out.size()) / SAMPLE_RATE;
    std::fprintf(stderr, "wrote %s: %.2f s audio, %.1f ms, RTF %.3f\n", a.out.c_str(), audio, ms,
                 std::max(ms, 1e-9) / (audio * 1000.0));
    return 0;
}
