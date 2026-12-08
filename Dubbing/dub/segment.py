"""Split over-long ASR segments so none exceeds the TTS model's frame budget.

F5-TTS caps the total mel sequence by a fixed positional-embedding table (the
DiT backbone uses 8192 frames ~87s; the UNetT variant uses 4096 frames ~43.7s).
To stay safely within budget we split any ASR segment longer than ``max_frames``
(default 4096 = 43.69s at 24 kHz / hop 256) into several sub-segments.

Splits prefer the Whisper **word timestamps** as boundaries, so each sub-segment
keeps matching audio+text; if a segment has no word timings we fall back to an
even time split. This runs right after ASR and before diarization, so the
speaker labels are assigned to the already-split segments.
"""
from __future__ import annotations

from math import ceil

# F5-TTS mel-frame basis (24 kHz audio, hop length 256).
SR = 24000
HOP = 256
FPS = SR / HOP          # 93.75 frames per second


def frames_of(seconds: float) -> int:
    """Number of mel frames spanned by ``seconds`` of audio."""
    return int(round(seconds * FPS))


def _field(w, name):
    """Read a word field from either a Word dataclass or a plain dict."""
    return getattr(w, name) if hasattr(w, name) else w[name]


def _flush(words: list, start: float) -> dict:
    end = _field(words[-1], "end")
    text = " ".join(_field(w, "text") for w in words).strip()
    return {"start": float(start), "end": float(end), "text": text, "words": list(words)}


def _split_by_words(seg: dict, words: list, max_sec: float) -> list[dict]:
    """Group words into sub-segments, each spanning at most ``max_sec``."""
    subs: list[dict] = []
    cur: list = []
    cur_start: float | None = None
    for w in words:
        ws, we = _field(w, "start"), _field(w, "end")
        # Starting this word would push the current window past the limit -> flush.
        if cur and (we - cur_start) > max_sec:
            subs.append(_flush(cur, cur_start))
            cur, cur_start = [], None
        if cur_start is None:
            cur_start = ws
        cur.append(w)
    if cur:
        subs.append(_flush(cur, cur_start))
    return subs


def _even_text_chunks(text: str, n: int) -> list[str]:
    """Split text into ``n`` roughly equal whitespace-delimited chunks."""
    words = text.split()
    if not words:
        return [""] * n
    per = ceil(len(words) / n)
    chunks = [" ".join(words[i * per:(i + 1) * per]) for i in range(n)]
    while len(chunks) < n:
        chunks.append("")
    return chunks[:n]


def _split_by_time(seg: dict, max_sec: float) -> list[dict]:
    """Fallback: split [start, end] into equal pieces (no word timings)."""
    start, end = seg["start"], seg["end"]
    n = max(1, ceil((end - start) / max_sec))
    step = (end - start) / n
    chunks = _even_text_chunks(seg.get("text", ""), n)
    subs = []
    for i in range(n):
        s = start + i * step
        e = end if i == n - 1 else start + (i + 1) * step
        subs.append({"start": float(s), "end": float(e), "text": chunks[i], "words": []})
    return subs


def split_long_segments(segments: list[dict], max_sec: float = 12.0) -> list[dict]:
    """Return a new segment list where no segment exceeds ``max_sec`` seconds.

    The default 12 s is SPRING_F5's internal reference-clip limit:
    ``preprocess_ref_audio_text`` clips any reference longer than 12 s, so a
    segment beyond 12 s would have its own-clip reference truncated (and its
    audio would no longer match the full transcript we pass as ref_text). Keeping
    every segment <= 12 s means each own-clip reference is used whole. (This also
    stays well clear of the 22 s F5-TTS chunking breakpoint, where the formula
    divides by ``(22 - ref_seconds)``.) Segments already within budget pass
    through unchanged; longer ones are split (by word timestamps when available,
    else by even time).
    """
    out: list[dict] = []
    for seg in segments:
        if (seg["end"] - seg["start"]) <= max_sec:
            out.append(seg)
            continue
        words = seg.get("words") or []
        out.extend(_split_by_words(seg, words, max_sec) if words
                   else _split_by_time(seg, max_sec))
    return out
