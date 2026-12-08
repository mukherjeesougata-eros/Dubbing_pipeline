"""Stage 6 - Output generation (duration alignment, overlay, remux).

Paper Step 6 + section 2.3 features:
  * Duration Alignment (toggle): time-stretch each synthesized utterance to its
    source timestamp slot for lip-sync. When off, utterances are laid down
    sequentially with a 1 s pause.
  * Speech Rate: global 0.5x-1.5x speed control (applied in the non-aligned path;
    in aligned mode the slot length governs duration).
  * Output "with tracks" (dub mixed under the music/effects bed) or "without".
  * If the input was a video, the dubbed audio is remuxed back onto it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import config
from dub import io_utils
from dub.schema import Utterance


def _time_stretch(audio: np.ndarray, rate: float) -> np.ndarray:
    """Stretch without changing pitch. rate > 1 => faster/shorter."""
    if audio.size == 0 or abs(rate - 1.0) < 1e-3:
        return audio
    try:
        import librosa

        return librosa.effects.time_stretch(audio, rate=rate).astype(np.float32)
    except Exception:
        # Fallback: linear resample (changes pitch slightly) rather than failing.
        n = max(1, int(round(len(audio) / rate)))
        idx = np.linspace(0, len(audio) - 1, n)
        return np.interp(idx, np.arange(len(audio)), audio).astype(np.float32)


def _resample(audio: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to or audio.size == 0:
        return audio
    try:
        import librosa

        return librosa.resample(audio, orig_sr=sr_from, target_sr=sr_to).astype(np.float32)
    except Exception:
        n = int(round(len(audio) * sr_to / sr_from))
        idx = np.linspace(0, len(audio) - 1, n)
        return np.interp(idx, np.arange(len(audio)), audio).astype(np.float32)


def _load_synth(u: Utterance) -> tuple[np.ndarray, int]:
    audio, sr = io_utils.load_wav(u.synth_path)
    return audio, sr


def build_vocal_track(
    utterances: list[Utterance],
    duration_align: bool,
    speech_rate: float = 1.0,
    pause: float = config.DEFAULT_PAUSE_SEC,
    sr: int = config.SR_TTS,
    total_sec: float | None = None,
) -> np.ndarray:
    """Assemble all synthesized utterances into one continuous vocal track."""
    print("duration_align++++++++++++++--------------------------!!!!!!!!!!!!!!!!!!!!", duration_align)
    utts = [u for u in utterances if u.synth_path]
    if not utts:
        return np.zeros(0, dtype=np.float32)

   #sr=16000
    #speech_rate = float(np.clip(speech_rate, config.SPEECH_RATE_MIN, config.SPEECH_RATE_MAX))

    if duration_align:
        print("inside if duration_align*&&&&&&&&&&", duration_align)
        # Size the canvas to the demux-stage audio duration (the full source
        # length) when provided, so the vocal track is exactly as long as the
        # original audio; otherwise fall back to the last utterance end + 0.5 s.
        if total_sec is None:
            total_sec = max(u.end for u in utts) + 0.5
        print("total_sec", total_sec)
        track = np.zeros(int(round(total_sec * sr)), dtype=np.float32)
        for u in utts:
            audio, a_sr = _load_synth(u)
            audio = _resample(audio, a_sr, sr)
            print("a_sr,sr--------------------------------------------------------------------------------", a_sr,sr)
            # No time-stretch: fix_duration already sized the clip to the source
            # slot. Paste it at the utterance's source start time; the silence
            # before it is exactly (u.start - previous u.end), so timing matches
            # the source and never drifts.
            start = int(u.start * sr)
            end = min(start + len(audio), len(track))
           #track[start:end] += audio[: end - start]
            track[start:end] += audio
        return track

    # Sequential layout with inter-utterance pause.
    print("after duration_align if block")
    chunks: list[np.ndarray] = []
    gap = np.zeros(int(pause * sr), dtype=np.float32)
    for i, u in enumerate(utts):
        audio, a_sr = _load_synth(u)
       #print("a_sr,sr--------------------------------------------------------------------------------", a_sr,sr)
        audio = _resample(audio, a_sr, sr)
        audio = _time_stretch(audio, rate=speech_rate)
        if i > 0:
            chunks.append(gap)
        chunks.append(audio)
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def _mix_with_accompaniment(
    vocal_track: np.ndarray, accompaniment_path: str, sr: int,
) -> np.ndarray:
    bg, bg_sr = io_utils.load_wav(accompaniment_path)
    bg = _resample(bg, bg_sr, sr)
    n = max(len(vocal_track), len(bg))
    out = np.zeros(n, dtype=np.float32)
    out[: len(vocal_track)] += vocal_track
    out[: len(bg)] += bg
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 1.0:
        out = out / peak * 0.98
    return out


def generate_output(
    utterances: list[Utterance],
    out_path: str | Path,
    duration_align: bool,
    with_tracks: bool,
    accompaniment_path: str | None,
    speech_rate: float = 1.0,
    source_media: str | None = None,
    is_video: bool = False,
    sr: int = config.SR_TTS,
    total_sec: float | None = None,
) -> Path:
    """Produce the final dubbed media file.

    ``total_sec`` (when given) fixes the assembled vocal track's length to the
    demux-stage audio duration, so the output is exactly as long as the source.

    Returns the path actually written (audio wav, or a video if the source was
    video and remux succeeded).
    """
    out_path = Path(out_path)
   #print("r inside generate_output"
    # Assemble at the TTS-native rate, then resample the finished track to the
    # requested output rate `sr`.
    vocal_track = build_vocal_track(
        utterances, duration_align, speech_rate, sr=sr, total_sec=total_sec)
   #vocal_track = _resample(vocal_track, sr_from=16000, sr_to=44100)

    if with_tracks and accompaniment_path:
        final_audio = _mix_with_accompaniment(vocal_track, accompaniment_path, sr)
    else:
        final_audio = vocal_track

    audio_out = out_path.with_suffix(".wav")
    io_utils.save_wav(audio_out, final_audio, sr)

    if is_video and source_media:
        video_out = out_path.with_suffix(".mp4")
        io_utils.mux_audio_to_video(source_media, audio_out, video_out)
        return video_out
    return audio_out
