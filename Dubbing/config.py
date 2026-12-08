"""Central configuration for the dubbing pipeline.

Implements the model/stage choices described in Raju & Konam, "End-to-End Indian
Language Dubbing with Zero-Shot Speaker Preservation" (Interspeech 2025).

Anything here can be overridden with an environment variable so the pipeline is
portable across machines (checkpoints, HF token, device).
"""
from __future__ import annotations

import os
from pathlib import Path


# --------------------------------------------------------------------------- #
# Device
# --------------------------------------------------------------------------- #
def _default_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


DEVICE: str = os.getenv("DUB_DEVICE", _default_device())

# --------------------------------------------------------------------------- #
# Sample rates
# --------------------------------------------------------------------------- #
SR_STANDARD: int = 24000   # standardized working rate for separation / TTS output
SR_VOCALS: int = 16000     # ASR / diarization expect 16 kHz mono
SR_TTS: int = 24000        # IndicF5 / Vocos native output rate

# --------------------------------------------------------------------------- #
# Model identifiers  (Stage -> model, per the paper)
# --------------------------------------------------------------------------- #
# Stage 1 - Source separation: Demucs hybrid transformer (htdemucs) [ref 1]
DEMUCS_MODEL: str = os.getenv("DUB_DEMUCS_MODEL", "htdemucs")

# Stage 2 - ASR / LID / word timestamps: Whisper large-v3 [ref 3]
WHISPER_MODEL: str = os.getenv("DUB_WHISPER_MODEL", "large-v3")
WHISPER_COMPUTE_TYPE: str = os.getenv("DUB_WHISPER_COMPUTE", "float16" if DEVICE == "cuda" else "int8")

# Stage 3 - Speaker diarization: pyannote.audio [ref 4]
DIARIZE_MODEL: str = os.getenv("DUB_DIARIZE_MODEL", "pyannote/speaker-diarization-3.1")

# Stage 4 - Machine translation: IndicTrans2 [ref 5]
IT2_EN_INDIC: str = os.getenv("DUB_IT2_EN_INDIC", "ai4bharat/indictrans2-en-indic-1B")
IT2_INDIC_EN: str = os.getenv("DUB_IT2_INDIC_EN", "ai4bharat/indictrans2-indic-en-1B")
IT2_INDIC_INDIC: str = os.getenv("DUB_IT2_INDIC_INDIC", "ai4bharat/indictrans2-indic-indic-1B")

# Stage 5 - Zero-shot TTS (F5-TTS + Vocos) [ref 6].
# The paper's own fine-tuned weights are in-house. SPRINGLab/SPRING_F5 is an open
# F5-TTS model (F5-TTS Base arch, ~330M params) covering 24 Indic languages +
# English with zero-shot voice cloning at 24 kHz. Its AutoModel call takes an
# extra `lang` arg (see dub/tts.py). Needs: pip install
# git+https://github.com/ArigalaAdarsh/SPRING_F5.git . Swap via F5_CKPT
# (e.g. ai4bharat/IndicF5, whose call omits `lang` — handled gracefully).
TTS_MODEL: str = os.getenv("F5_CKPT", "SPRINGLab/SPRING_F5")

# --------------------------------------------------------------------------- #
# Credentials
# --------------------------------------------------------------------------- #
# pyannote gated models require an accepted licence + a HF token.
HF_TOKEN: str | None = (
    os.getenv("HF_TOKEN")
    or os.getenv("HUGGINGFACE_TOKEN")
    or os.getenv("PYANNOTE_TOKEN")
)

# --------------------------------------------------------------------------- #
# Language maps
# --------------------------------------------------------------------------- #
# English + the nine Indic languages the paper supports.
# key: short code used on the CLI / returned by Whisper
# value: (human name, IndicTrans2 FLORES-style tag)
LANGUAGES: dict[str, tuple[str, str]] = {
    "en": ("English", "eng_Latn"),
    "bn": ("Bengali", "ben_Beng"),
    "gu": ("Gujarati", "guj_Gujr"),
    "hi": ("Hindi", "hin_Deva"),
    "kn": ("Kannada", "kan_Knda"),
    "ml": ("Malayalam", "mal_Mlym"),
    "mr": ("Marathi", "mar_Deva"),
    "pa": ("Punjabi", "pan_Guru"),
    "ta": ("Tamil", "tam_Taml"),
    "te": ("Telugu", "tel_Telu"),
    # Added for the web UI's extended menus. All are IndicTrans2 languages (so
    # they have a FLORES tag) and are covered by SPRING_F5 TTS. Note: Whisper
    # only transcribes a subset of these, so the UI offers only "ur"/"ne" (plus
    # the originals) as SOURCE languages; the rest are target-only. Script picks:
    # Kashmiri -> Perso-Arabic, Sindhi -> Devanagari, Manipuri -> Meitei Mayek.
    "ur": ("Urdu", "urd_Arab"),
    "ne": ("Nepali", "npi_Deva"),
    "as": ("Assamese", "asm_Beng"),
    "brx": ("Bodo", "brx_Deva"),
    "ks": ("Kashmiri", "kas_Arab"),
    "kok": ("Konkani", "gom_Deva"),
    "mai": ("Maithili", "mai_Deva"),
    "mni": ("Manipuri", "mni_Mtei"),
    "or": ("Odia", "ory_Orya"),
    "sa": ("Sanskrit", "san_Deva"),
    "sat": ("Santali", "sat_Olck"),
    "sd": ("Sindhi", "snd_Deva"),
    "doi": ("Dogri", "doi_Deva"),
}

SUPPORTED_LANGS = tuple(LANGUAGES.keys())


def flores_tag(lang: str) -> str:
    """Map a short language code to its IndicTrans2 FLORES tag."""
    if lang not in LANGUAGES:
        raise ValueError(
            f"Unsupported language {lang!r}. Supported: {', '.join(SUPPORTED_LANGS)}"
        )
    return LANGUAGES[lang][1]


def lang_name(lang: str) -> str:
    return LANGUAGES.get(lang, (lang, ""))[0]


# --------------------------------------------------------------------------- #
# Output / working-dir layout
# --------------------------------------------------------------------------- #
DEFAULT_WORKDIR: Path = Path(os.getenv("DUB_WORKDIR", "runs"))

# Feature defaults (paper section 2.3)
DEFAULT_PAUSE_SEC: float = 1.0        # inter-utterance pause when duration-align is OFF
SPEECH_RATE_MIN: float = 0.5
SPEECH_RATE_MAX: float = 1.5
