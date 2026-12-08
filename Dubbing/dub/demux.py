"""Step 0 - Demux: separate a source video into its component streams.

The user's primary input is a video path. This step pulls the **audio track**
out of that video into a standardized mono wav, which the rest of the pipeline
(separation -> ASR -> ... -> TTS -> merge) consumes.

Frame extraction and video-reassembly helpers are included but intentionally
left **unwired** for now (per current scope: audio only). Wiring them later is a
one-call change in ``pipeline.py`` / ``dub/merge.py``.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import config
from dub import io_utils


def has_audio_stream(video_path: str | Path) -> bool:
    """Return True if the container has at least one audio stream.

    Uses ffprobe when available; if ffprobe is missing we optimistically assume
    an audio stream is present (ffmpeg will error later if not).
    """
    if shutil.which("ffprobe") is None:
        return True
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "a",
            "-show_entries", "stream=index",
            "-of", "csv=p=0",
            str(video_path),
        ],
        capture_output=True, text=True,
    )
    return bool(proc.stdout.strip())


def extract_audio(
    video_path: str | Path,
    out_wav: str | Path,
    sr: int = config.SR_STANDARD,
) -> Path:
    """Demux the audio track from ``video_path`` into a standardized mono wav.

    This is Step 0 of the pipeline: video in, audio out. The returned wav is the
    single hand-off into the audio pipeline.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not has_audio_stream(video_path):
        raise RuntimeError(
            f"No audio stream found in {video_path}. Cannot dub a silent video."
        )
    # io_utils.to_standard_wav already runs ffmpeg with -vn (drop video),
    # downmix to mono, resample, and PCM-encode -- exactly the demux we want.
    return io_utils.to_standard_wav(video_path, out_wav, sr)


# --------------------------------------------------------------------------- #
# Future hooks (NOT used yet - frame handling is out of current scope).
# Kept here so enabling image-frame segregation / video rebuild later is a
# small, localized change.
# --------------------------------------------------------------------------- #
def probe_sample_rate(media_path: str | Path) -> int:
    """Return the audio sample rate (Hz) of the source media's first audio stream.

    Works for both video and plain-audio inputs. This is the ORIGINAL input rate,
    used so Step 6 merges and writes the dub at the source rate rather than the
    24 kHz internal working rate. Raises if the rate cannot be determined, so the
    output never silently falls back to the wrong rate.
    """
    if shutil.which("ffprobe") is None:
        raise RuntimeError("ffprobe not found; cannot read source sample rate")
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=sample_rate",
            "-of", "csv=p=0",
            str(media_path),
        ],
        capture_output=True, text=True,
    )
    raw = proc.stdout.strip()
    if not raw.isdigit():
        raise RuntimeError(
            f"could not read audio sample rate from {media_path!r} "
            f"(ffprobe output: {raw!r})")
    return int(raw)


def probe_fps(video_path: str | Path) -> float:
    """Return the video's frame rate (frames per second)."""
    if shutil.which("ffprobe") is None:
        return 25.0
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=r_frame_rate",
            "-of", "csv=p=0",
            str(video_path),
        ],
        capture_output=True, text=True,
    )
    raw = proc.stdout.strip()
    try:
        num, den = raw.split("/")
        return float(num) / float(den) if float(den) else float(num)
    except Exception:
        return 25.0


def extract_frames(
    video_path: str | Path,
    frames_dir: str | Path,
    fps: float | None = None,
) -> Path:
    """Extract image frames to ``frames_dir`` (PNG). Unused in the current flow."""
    frames_dir = Path(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-i", str(video_path)]
    if fps:
        cmd += ["-vf", f"fps={fps}"]
    cmd += [str(frames_dir / "frame_%07d.png")]
    io_utils._run(cmd)
    return frames_dir
