"""Stage 2 - Transcription + language ID + word timestamps (Whisper large-v3).

Paper Step 2: transcribe the extracted vocal track into text for the detected
language. We use faster-whisper (CTranslate2 backend) with ``word_timestamps``
so diarization (Stage 3) and duration alignment (Stage 6) have per-word timing.

Reference: Radford et al., "Robust Speech Recognition via Large-Scale Weak
Supervision" (Whisper, arXiv:2212.04356).
"""
from __future__ import annotations

from pathlib import Path

import config
from dub.schema import Word

_MODEL = None


def _get_model():
    global _MODEL
    if _MODEL is None:
        from faster_whisper import WhisperModel

        _MODEL = WhisperModel(
            config.WHISPER_MODEL,
            device=config.DEVICE,
            compute_type=config.WHISPER_COMPUTE_TYPE,
        )
    return _MODEL


def transcribe(vocals_path: str | Path, language: str | None = None) -> dict:
    """Transcribe ``vocals_path``.

    Args:
        vocals_path: 16 kHz mono vocal track.
        language: short code (e.g. "hi") to force; None -> auto-detect.

    Returns:
        dict with keys:
            "language": detected/forced short code
            "segments": list of {"start","end","text","words":[Word,...]}
    """
    model = _get_model()
    segments_gen, info = model.transcribe(
        str(vocals_path),
        language=language,
        word_timestamps=True,
        vad_filter=True,
    )

    segments: list[dict] = []
    for seg in segments_gen:
        words = [
            Word(text=w.word.strip(), start=float(w.start), end=float(w.end))
            for w in (seg.words or [])
            if w.start is not None and w.end is not None
        ]
        segments.append({
            "start": float(seg.start),
            "end": float(seg.end),
            "text": seg.text.strip(),
            "words": words,
        })

    return {"language": info.language, "segments": segments}
