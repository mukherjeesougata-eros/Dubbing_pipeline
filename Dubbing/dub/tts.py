"""Stage 5 - Zero-shot, speaker-preserving synthesis (SPRING_F5 = F5-TTS + Vocos).

Paper Step 5: synthesize the translated text conditioned on a reference voice
(the separated source vocal by default, or an uploaded/preset reference). This
reference-guided flow-matching model clones the source speaker's timbre and
prosody without any per-speaker training (zero-shot).

The paper fine-tunes F5-TTS in-house. We use SPRINGLab/SPRING_F5, an open F5-TTS
Base model (~330M params) covering 24 Indic languages + English, loaded through
transformers AutoModel (trust_remote_code). Its call takes an extra `lang` arg.
Install its remote-code deps with:
    pip install git+https://github.com/ArigalaAdarsh/SPRING_F5.git
Swap the checkpoint via the F5_CKPT env var (e.g. ai4bharat/IndicF5).

Reference: Chen et al., "F5-TTS: A Fairytaler that Fakes Fluent and Faithful
Speech with Flow Matching" (arXiv:2410.06885).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

import config
from dub import io_utils
from dub.schema import Utterance

# F5-TTS's DiT precomputes positional embeddings up to 8192 frames. The total
# sequence = ref_audio_frames + gen_frames, where gen_frames scales with the
# gen-text length relative to the reference. Degenerate ASR segments can produce
# very long texts that exceed this, so we cap each synthesis call's text.
_TTS_CHARS_MIN = 60
_TTS_CHARS_MAX = 200
# Sentence terminators incl. the Indic danda/double-danda.
_SENT_SPLIT = re.compile(r"(?<=[।॥.!?])\s+")

_MODEL = None

# Reference-clip bounds for cloning: long enough to capture timbre, short enough
# to stay in the model's comfortable prompt range.
_REF_MIN_SEC = 3.0
_REF_MAX_SEC = 12.0      # SPRING_F5 clips any reference over 12s internally


_TA_PATCHED = False


def _patch_torchaudio_io() -> None:
    """Route torchaudio.load/save/info through soundfile.

    torchaudio 2.11 delegates these to torchcodec, whose native lib
    (libtorchcodec_image.so) fails to load in this env. f5_tts calls
    torchaudio.load() to read the reference clip, so we replace these three
    functions with soundfile-backed equivalents (soundfile works fine here).
    """
    global _TA_PATCHED
    if _TA_PATCHED:
        return
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio

    def _load(filepath, *args, **kwargs):
        data, sr = sf.read(str(filepath), dtype="float32", always_2d=True)  # (time, ch)
        return torch.from_numpy(data.T.copy()), sr                          # (ch, time)

    def _save(filepath, src, sample_rate, *args, **kwargs):
        data = np.asarray(src.detach().cpu().numpy() if hasattr(src, "detach") else src)
        if data.ndim == 2:
            data = data.T                                                   # (ch,time)->(time,ch)
        sf.write(str(filepath), data, int(sample_rate))

    def _info(filepath, *args, **kwargs):
        meta = sf.info(str(filepath))
        return type("AudioInfo", (), {
            "sample_rate": meta.samplerate, "num_frames": meta.frames,
            "num_channels": meta.channels, "bits_per_sample": 16, "encoding": "PCM_S",
        })()

    torchaudio.load, torchaudio.save, torchaudio.info = _load, _save, _info
    _TA_PATCHED = True


def _get_model():
    global _MODEL
    if _MODEL is None:
        _patch_torchaudio_io()   # must precede model use (its forward calls torchaudio.load)
        from transformers import AutoModel

        _MODEL = AutoModel.from_pretrained(config.TTS_MODEL, trust_remote_code=True)
        _MODEL = _MODEL.to(config.DEVICE)
    return _MODEL


def build_speaker_references(
    utterances: list[Utterance],
    vocals_audio: np.ndarray,
    sr: int,
    out_dir: str | Path,
) -> dict[str, tuple[str, str]]:
    """For each speaker, cut one representative clean reference clip + its text.

    Returns {speaker: (ref_wav_path, ref_text)}. Uses the speaker's longest
    source utterance (capped at _REF_MAX_SEC) as the zero-shot prompt.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    best: dict[str, Utterance] = {}
    for u in utterances:
        cur = best.get(u.speaker)
        if cur is None or u.duration > cur.duration:
            best[u.speaker] = u

    refs: dict[str, tuple[str, str]] = {}
    for speaker, u in best.items():
        end = min(u.end, u.start + _REF_MAX_SEC)
        clip = io_utils.slice_audio(vocals_audio, sr, u.start, end)
        ref_path = out_dir / f"ref_{speaker}.wav"
        io_utils.save_wav(ref_path, clip, sr)
        refs[speaker] = (str(ref_path), u.source_text)
    return refs


def build_utterance_references(
    utterances: list[Utterance],
    vocals_audio: np.ndarray,
    sr: int,
    out_dir: str | Path,
) -> list[Utterance]:
    """Use each utterance's OWN vocal span as its reference (per-utterance).

    For an utterance spanning [start, end] (seconds, from the ASR timestamps),
    cut that exact slice of the separated vocal track and use it, together with
    the utterance's own source text, as the zero-shot reference. This sets
    ``ref_audio_path`` / ``ref_text`` on each utterance in place (which
    ``synthesize`` then prefers over any speaker-level reference).

    The reference clip is capped at ``_REF_MAX_SEC`` so a degenerate multi-minute
    segment cannot produce an over-long reference (which would break F5-TTS's
    chunking / exceed its sequence limit).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for u in utterances:
        #end = min(u.end, u.start + _REF_MAX_SEC)
        clip = io_utils.slice_audio(vocals_audio, sr, u.start, u.end)
        ref_path = out_dir / f"ref_utt_{u.id:04d}.wav"
        io_utils.save_wav(ref_path, clip, sr)
        u.ref_audio_path = str(ref_path)
        u.ref_text = u.source_text
    return utterances


def _split_text(text: str, max_chars: int) -> list[str]:
    """Split ``text`` into pieces of at most ``max_chars`` characters.

    Prefers sentence boundaries; hard-splits on whitespace when a single
    sentence still exceeds ``max_chars`` (e.g. a long run-on with no
    punctuation) so no piece can blow past the model's sequence limit.
    """
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    pieces: list[str] = []
    cur = ""
    for unit in _SENT_SPLIT.split(text):
        unit = unit.strip()
        if not unit:
            continue
        while len(unit) > max_chars:                 # unsplittable long run-on
            cut = unit.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            pieces.append(unit[:cut].strip())
            unit = unit[cut:].strip()
        if not cur:
            cur = unit
        elif len(cur) + 1 + len(unit) <= max_chars:
            cur += " " + unit
        else:
            pieces.append(cur)
            cur = unit
    if cur:
        pieces.append(cur)
    return [p for p in pieces if p]


def _call_model(model, text: str, ref_audio_path: str, ref_text: str, lang: str | None):
    kwargs = {"ref_audio_path": str(ref_audio_path), "ref_text": ref_text or ""}
    if lang:
        try:
            return model(text, lang=lang, **kwargs)
        except TypeError:
            return model(text, **kwargs)   # model (e.g. IndicF5) has no `lang`
    return model(text, **kwargs)


def _supports_fix_duration(model) -> bool:
    """SPRING_F5 exposes ema_model/vocoder so we can drive fix_duration directly."""
    return all(hasattr(model, a) for a in ("ema_model", "vocoder", "_device"))


def _synth_fix_duration(model, text, ref_audio_path, ref_text, lang, target_sec) -> np.ndarray:
    """Single-shot synthesis whose GENERATED length is ~= ``target_sec`` seconds.

    F5-TTS's ``fix_duration`` is the TOTAL (reference + generated) duration; the
    reference frames are stripped off afterwards. So to get ~target_sec of
    generated speech we pass ``fix_duration = ref_seconds + target_sec``. The
    whole text is sent as ONE batch (no char-chunking): with a reference <= 12 s
    (SPRING_F5's internal clip limit) and a slot <= 12 s the total stays ~<= 24 s
    (~2250 frames), well under the 8192-frame limit.
    """
    import torchaudio
    from f5_tts.infer.utils_infer import (
        infer_batch_process,
        num2vec,
        preprocess_ref_audio_text,
    )

    # Mirror SPRING_F5.forward's preprocessing of the reference.
    ref_audio_proc, ref_text_proc = preprocess_ref_audio_text(str(ref_audio_path), ref_text or "")
    audio, sr = torchaudio.load(ref_audio_proc)        # soundfile-patched loader
    ref_sec = audio.shape[-1] / sr
    try:
        gen_text = num2vec(text, lang=lang) if lang else text   # numbers -> Indic words
    except Exception:
        gen_text = text

    model.ema_model.to(model._device)
    model.vocoder.to(model._device)
    wave, _out_sr, _spec = next(infer_batch_process(
        (audio, sr), ref_text_proc, [gen_text],        # single batch -> no chunking
        model.ema_model, model.vocoder,
        mel_spec_type="vocos", speed=model.config.speed,
        device=model._device,
        fix_duration=ref_sec + float(target_sec),      # TOTAL = reference + desired generated
    ))
    return np.asarray(wave if wave is not None else np.zeros(1), dtype=np.float32).squeeze()


def synthesize_utterance(
    target_text: str, ref_audio_path: str, ref_text: str, out_path: str | Path,
    lang: str | None = None, target_sec: float | None = None,
) -> Path:
    """Synthesize one utterance and write a 24 kHz wav.

    If ``target_sec`` is given (the source slot = u.end - u.start) and the model
    supports it, the clip is generated in ONE shot with ``fix_duration`` so its
    duration matches the slot (no char-chunking, no frame-splitting). Otherwise
    the text is split into character-bounded pieces and synthesized at natural
    length. ``lang`` is the target-language code (SPRING_F5 needs it; IndicF5
    does not).
    """
    model = _get_model()

    if target_sec and target_sec > 0 and _supports_fix_duration(model):
        audio = _synth_fix_duration(model, target_text, ref_audio_path, ref_text, lang, target_sec)
    else:
        Print("inside else of synthesize_utterance =============================================================================")
        # Natural-length synthesis with char chunking (fallback / non-SPRING models).
        max_chars = int(3.0 * max(1, len(ref_text or "")))
        max_chars = max(_TTS_CHARS_MIN, min(_TTS_CHARS_MAX, max_chars))
        pieces = _split_text(target_text, max_chars) or [target_text]
        chunks: list[np.ndarray] = []
        for piece in pieces:
            a = np.asarray(_call_model(model, piece, ref_audio_path, ref_text, lang),
                           dtype=np.float32).squeeze()
            if a.size:
                chunks.append(a)
        audio = np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)

    # F5-TTS models return audio roughly in int16 range in some builds; normalize.
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.0:
        audio = audio / 32768.0 if peak > 2.0 else audio / peak
    return io_utils.save_wav(out_path, audio, config.SR_TTS)


def synthesize(
    utterances: list[Utterance],
    references: dict[str, tuple[str, str]],
    out_dir: str | Path,
) -> list[Utterance]:
    """Synthesize every utterance, setting ``synth_path`` in place.

    Per-utterance ``ref_audio_path``/``ref_text`` (utterance-level control) take
    precedence over the speaker's default reference.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for u in utterances:
        #text = u.target_text or u.source_text
        text = u.target_text
        if not text.strip():
            continue
        if u.ref_audio_path:
            ref_audio, ref_text = u.ref_audio_path, (u.ref_text or "")
        else:
            print("inside else ref_audio_path assign ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")
            ref_audio, ref_text = references.get(u.speaker, (None, ""))
        if ref_audio is None:
            raise RuntimeError(f"No reference audio available for utterance {u.id}")

        out_path = out_dir / f"utt_{u.id:04d}_{u.speaker}.wav"
        # target_sec = source slot -> fix_duration makes the clip match that length.
        synthesize_utterance(text, ref_audio, ref_text, out_path,
                             lang=u.target_lang, target_sec=u.duration)
        u.synth_path = str(out_path)
    return utterances
