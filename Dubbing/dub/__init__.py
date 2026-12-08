"""Self-contained Indian-language dubbing pipeline.

Reproduces the workflow of Raju & Konam, "End-to-End Indian Language Dubbing
with Zero-Shot Speaker Preservation" (Interspeech 2025):

    0. demux     - split a source video into its audio track (Step 0)
    1. separate  - Demucs source separation (vocals / accompaniment)
    2. asr       - Whisper transcription + language ID + word timestamps
    3. diarize   - pyannote speaker diarization + speaker assignment
    4. translate - IndicTrans2 machine translation
    5. tts       - IndicF5 (F5-TTS + Vocos) zero-shot, speaker-preserving synthesis
    6. merge     - duration alignment, overlay with accompaniment, remux
"""

__all__ = [
    "schema",
    "io_utils",
    "demux",
    "separate",
    "asr",
    "diarize",
    "translate",
    "tts",
    "merge",
]
