"""Stage 3 - Speaker diarization + speaker assignment (pyannote.audio).

Paper Step 3: distinguish and annotate individual speakers, then align the
transcribed text with speaker labels + timestamps to form the editable
transcript. We run pyannote diarization on the vocal track and tag each ASR
segment with the speaker that overlaps it most.

Reference: Bredin et al., "pyannote.audio: neural building blocks for speaker
diarization" (arXiv:1911.01255).
"""
from __future__ import annotations

from pathlib import Path

import config
from dub.schema import Utterance

_PIPELINE = None


def _get_pipeline():
    global _PIPELINE
    if _PIPELINE is None:
        import torch
        from pyannote.audio import Pipeline

        if not config.HF_TOKEN:
            raise RuntimeError(
                "pyannote diarization needs a Hugging Face token. Accept the model "
                "licence and set HF_TOKEN (see README)."
            )
        # pyannote.audio 4.x renamed use_auth_token -> token.
        pipe = Pipeline.from_pretrained(config.DIARIZE_MODEL, token=config.HF_TOKEN)
        _PIPELINE = pipe.to(torch.device(config.DEVICE))
    return _PIPELINE


def diarize(vocals_path: str | Path) -> list[dict]:
    """Return speaker turns as [{"speaker","start","end"}, ...]."""
    import torch

    from dub import io_utils

    pipeline = _get_pipeline()
    # Feed an in-memory waveform instead of a file path so diarization does NOT
    # depend on torchcodec's native decoder (which can fail to load). pyannote
    # accepts {"waveform": (channel, time) tensor, "sample_rate": int}.
    audio, sr = io_utils.load_wav(vocals_path)          # mono float32 numpy
    waveform = torch.from_numpy(audio).unsqueeze(0)     # (1, time)
    output = pipeline({"waveform": waveform, "sample_rate": sr})
    # pyannote.audio 4.x wraps the result in a DiarizeOutput whose .speaker_diarization
    # is the Annotation; older versions return the Annotation directly.
    annotation = getattr(output, "speaker_diarization", output)
    turns = [
        {"speaker": str(speaker), "start": float(turn.start), "end": float(turn.end)}
        for turn, _, speaker in annotation.itertracks(yield_label=True)
    ]
    turns.sort(key=lambda t: t["start"])
    return turns


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def assign_speaker(start: float, end: float, turns: list[dict]) -> str:
    """Pick the diarization speaker with the largest overlap for [start, end]."""
    best_speaker, best_ov = "SPEAKER_00", 0.0
    for t in turns:
        ov = _overlap(start, end, t["start"], t["end"])
        if ov > best_ov:
            best_ov, best_speaker = ov, t["speaker"]
    return best_speaker


def build_utterances(
    asr_segments: list[dict],
    turns: list[dict],
    source_lang: str,
    target_lang: str,
) -> list[Utterance]:
    """Combine ASR segments + diarization turns into labelled Utterances."""
    utterances: list[Utterance] = []
    for i, seg in enumerate(asr_segments):
        if not seg["text"]:
            continue
        speaker = assign_speaker(seg["start"], seg["end"], turns) if turns else "SPEAKER_00"
        utterances.append(
            Utterance(
                id=i,
                speaker=speaker,
                start=float(seg["start"]),
                end=float(seg["end"]),
                source_text=seg["text"],
                source_lang=source_lang,
                target_lang=target_lang,
                words=seg.get("words", []),
            )
        )
    return utterances
