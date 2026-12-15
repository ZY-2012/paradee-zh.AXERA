"""Paradee-zh 8M bilingual TTS on AX650 (hybrid CPU decoder + NPU head)."""
from .tts import ParadeeAX

__version__ = "0.2.0"
__all__ = ["ParadeeAX"]
