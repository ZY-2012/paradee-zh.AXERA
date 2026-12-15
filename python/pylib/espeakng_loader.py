"""Minimal espeakng_loader shim for the AX650 board.

The board already ships espeak-ng (binary + shared library + data); this shim
just tells misaki/phonemizer where they are, avoiding the PyPI wheel that
bundles its own copy.
"""
import os

_LIB = "/usr/lib/aarch64-linux-gnu/libespeak-ng.so.1"
_DATA = "/usr/lib/aarch64-linux-gnu/espeak-ng-data"

def get_library_path():
    return _LIB

def get_data_path():
    return _DATA

def get_espeakng_library_path():
    return _LIB

def get_espeakng_data_path():
    return _DATA
