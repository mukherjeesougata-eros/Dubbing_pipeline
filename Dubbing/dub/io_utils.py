"""I/O helpers: input normalization, YouTube download, audio slicing, remux.

All audio-format work goes through ffmpeg (present at /usr/bin/ffmpeg); YouTube
URLs are fetched with yt-dlp. These implement the "standardized audio format"
conversion of the paper's Step 1 (Input Processing).
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".flv"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus"}


def _run(cmd: list[str]) -> None:
    """Run a subprocess, raising with captured stderr on failure."""
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr[-2000:]}"
        )


def is_url(s: str) -> bool:
    return s.startswith("http://") or s.startswith("https://")


def is_video(path: str | Path) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTS


def download_media(url: str, out_dir: str | Path) -> Path:
    """Download a (YouTube or other) URL to a local media file via yt-dlp."""
    if shutil.which("yt-dlp") is None:
        raise RuntimeError("yt-dlp not found. `pip install yt-dlp` to use URL inputs.")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_tmpl = str(out_dir / "download.%(ext)s")
    _run(["yt-dlp", "-f", "bv*+ba/b", "-o", out_tmpl, url])
    files = sorted(out_dir.glob("download.*"))
    if not files:
        raise RuntimeError(f"yt-dlp produced no file for {url}")
    return files[0]


def to_standard_wav(input_path: str | Path, out_path: str | Path, sr: int) -> Path:
    """Decode any audio/video into mono PCM wav at the given sample rate."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _run([
        "ffmpeg", "-y", "-i", str(input_path),
        "-vn", "-ac", "1", "-ar", str(sr),
        "-acodec", "pcm_s16le", str(out_path),
    ])
    return out_path


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Load a wav as float32 mono in [-1, 1]."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio, sr


def duration_sec(path: str | Path) -> float:
    """Return an audio file's duration in seconds (reads the header, not samples)."""
    info = sf.info(str(path))
    return info.frames / float(info.samplerate)


def save_wav(path: str | Path, audio: np.ndarray, sr: int) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(audio, dtype=np.float32), sr)
    return path


def slice_audio(
    audio: np.ndarray, sr: int, start: float, end: float,
    pad: float = 0.0,
) -> np.ndarray:
    """Return the [start-pad, end+pad] slice (seconds) of a mono waveform."""
    a = max(0, int((start - pad) * sr))
    b = min(len(audio), int((end + pad) * sr))
    if b <= a:
        return np.zeros(0, dtype=np.float32)
    return audio[a:b]


def mux_audio_to_video(
    video_path: str | Path, audio_path: str | Path, out_path: str | Path,
) -> Path:
    """Replace a video's audio track with ``audio_path`` (re-encode audio only)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _run([
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-i", str(audio_path),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-shortest", str(out_path),
    ])
    return out_path
