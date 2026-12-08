"""Stage 1 - Source separation (Demucs htdemucs).

Paper Step 1: isolate the vocal component from background/music. We use the
2-stem htdemucs split (vocals / no_vocals); the "no_vocals" stem is the music +
effects bed that Step 6 re-mixes under the synthesized dub.

Reference: Rouard, Massa & Defossez, "Hybrid Transformers for Music Source
Separation" (arXiv:2211.08553).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import config


def separate(input_wav: str | Path, out_dir: str | Path) -> tuple[Path, Path]:
    """Split ``input_wav`` into (vocals_path, accompaniment_path).

    Returns paths to ``vocals.wav`` and ``no_vocals.wav`` produced by Demucs.
    """
    input_wav = Path(input_wav)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-m", "demucs",
        "-n", config.DEMUCS_MODEL,
        "--two-stems", "vocals",
        "-d", config.DEVICE,
        "-o", str(out_dir),
        str(input_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"demucs failed:\n{proc.stderr[-2000:]}")

    stem_dir = out_dir / config.DEMUCS_MODEL / input_wav.stem
    vocals = stem_dir / "vocals.wav"
    accompaniment = stem_dir / "no_vocals.wav"
    if not vocals.exists() or not accompaniment.exists():
        raise RuntimeError(f"Expected Demucs stems not found in {stem_dir}")
    return vocals, accompaniment
