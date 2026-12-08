"""Data structures passed between pipeline stages.

The ``AnnotatedTranscript`` is dumped to JSON after diarization and after
translation, giving the "editable interface" the paper describes (Steps 3 & 4):
a human can open the JSON, fix a transcription or a translation, and the later
stages pick up the edits.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Word:
    """A single ASR word with its timing (seconds, relative to source audio)."""
    text: str
    start: float
    end: float


@dataclass
class Utterance:
    """One diarized, translated and (eventually) synthesized speech unit."""
    id: int
    speaker: str
    start: float
    end: float
    source_text: str
    target_text: str = ""
    source_lang: str = ""
    target_lang: str = ""
    words: list[Word] = field(default_factory=list)
    # Per-utterance speaker reference (paper 2.3, "Utterance-Level Control").
    # None -> use the speaker's own source vocal slice (strict source match).
    ref_audio_path: str | None = None
    ref_text: str | None = None
    # Filled in by the TTS stage.
    synth_path: str | None = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class AnnotatedTranscript:
    """The full editable transcript for one media file."""
    media_path: str
    source_lang: str
    target_lang: str
    utterances: list[Utterance] = field(default_factory=list)
    # Paths to the separated stems, so later stages / reruns can find them.
    vocals_path: str | None = None
    accompaniment_path: str | None = None
    is_video: bool = False

    # ---- serialization -------------------------------------------------- #
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "AnnotatedTranscript":
        data = json.loads(Path(path).read_text())
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AnnotatedTranscript":
        utts = []
        for u in data.get("utterances", []):
            words = [Word(**w) for w in u.get("words", [])]
            u = {**u, "words": words}
            utts.append(Utterance(**u))
        return cls(
            media_path=data["media_path"],
            source_lang=data.get("source_lang", ""),
            target_lang=data.get("target_lang", ""),
            utterances=utts,
            vocals_path=data.get("vocals_path"),
            accompaniment_path=data.get("accompaniment_path"),
            is_video=data.get("is_video", False),
        )
