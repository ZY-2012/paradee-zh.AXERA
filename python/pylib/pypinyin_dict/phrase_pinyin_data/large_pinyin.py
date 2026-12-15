# -*- coding: utf-8 -*-
# Fast loader for the pre-built Kokoro/misaki phrase dictionary (411,957 entries).
# Building it from the 11 generated .py modules costs >2 min on AX650 CPU;
# unpickling + one load_phrases_dict() costs ~12 s.  Regenerate large_pinyin.pkl
# from upstream pypinyin_dict if the dictionary ever changes.
import os, pickle
_p = os.path.join(os.path.dirname(__file__), "large_pinyin.pkl")
with open(_p, "rb") as _f:
    phrases_dict = pickle.load(_f)


def load():
    from pypinyin import load_phrases_dict
    load_phrases_dict(phrases_dict)
