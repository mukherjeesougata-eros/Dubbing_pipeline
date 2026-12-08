# End-to-End Indian-Language Dubbing Pipeline

A self-contained reimplementation of the dubbing workflow in:

> Giri Raju, Sandeep Konam. **"End-to-End Indian Language Dubbing with
> Zero-Shot Speaker Preservation."** *Interspeech 2025*, pp. 4969–4970.

It takes an audio/video file (or a URL), transcribes it, translates it into a
target Indian language, and re-synthesizes the speech **in the original
speaker's voice** (zero-shot), then re-mixes it under the original music/effects
and (for video) remuxes it back onto the picture.

Supported languages: **English + Bengali, Gujarati, Hindi, Kannada, Malayalam,
Marathi, Punjabi, Tamil, Telugu.**

---

## Pipeline

Step 0 demuxes the **audio** out of the input video; steps 1–6 map 1:1 to the
paper.

| # | Stage | Module | Model |
|---|-------|--------|-------|
| 0 | Demux video → audio | `dub/demux.py` | ffmpeg (`-vn` audio extract) |
| 1 | Source separation | `dub/separate.py` | Demucs `htdemucs` (vocals / no_vocals) |
| 2 | Transcription + language ID + word timestamps | `dub/asr.py` | Whisper `large-v3` (faster-whisper) |
| 3 | Speaker diarization + alignment | `dub/diarize.py` | `pyannote/speaker-diarization-3.1` |
| 4 | Machine translation | `dub/translate.py` | IndicTrans2 (en↔indic, indic↔indic) |
| 5 | Zero-shot speaker-preserving TTS | `dub/tts.py` | `ai4bharat/IndicF5` (F5-TTS + Vocos) |
| 6 | Output generation (align, overlay, remux) | `dub/merge.py` | ffmpeg |

Orchestrated by [`pipeline.py`](pipeline.py); shared config in
[`config.py`](config.py); data structures in [`dub/schema.py`](dub/schema.py).

### Step 0 — demux (video in)
The user input is a **video path**. Step 0 ([`dub/demux.py`](dub/demux.py)) pulls
its audio track into a standardized mono wav and hands that to the audio
pipeline. Image-frame extraction and rebuilding the video from frames are
**not** wired yet (scoped out for now) — `dub/demux.py` has ready `extract_frames`
/ `probe_fps` helpers so enabling them later is a one-call change. Audio files
and URLs are still accepted and skip the video demux.

### Note on the TTS model
The paper fine-tunes F5-TTS on in-house data; those weights are not public.
**`ai4bharat/IndicF5`** is the faithful open equivalent — the same F5-TTS
architecture with the Vocos vocoder, trained on the same corpora the paper
lists (Rasa, IndicTTS, LIMMITS, IndicVoices-R). Point `F5_CKPT` at any other
F5-TTS checkpoint to swap it.

---

## Setup

These GPUs are **Blackwell (sm_120)** — they need a **CUDA 12.8+** build of
torch. Install that first, then the rest.

```bash
cd /devwork/Sougata/Dubbing/Dubbing_pipeline/latest

python -m venv .venv            # or: conda create -n dub python=3.11
source .venv/bin/activate

# 1) Blackwell-compatible torch FIRST
pip install --index-url https://download.pytorch.org/whl/cu128 torch torchaudio

# 2) everything else
pip install -r requirements.txt
```

### Hugging Face token (for pyannote)
`pyannote/speaker-diarization-3.1` is gated. Accept the licence on its model
page, create a token, then:

```bash
export HF_TOKEN=hf_xxx            # also accepted: HUGGINGFACE_TOKEN / PYANNOTE_TOKEN
```

Model weights (Whisper, Demucs, pyannote, IndicTrans2, IndicF5) download
automatically on first run and cache under `~/.cache/huggingface`.

---

## Usage

```bash
# Hindi dub of a video, lip-synced to the original timing, music kept:
python pipeline.py --input talk.mp4 --target-lang hi --duration-align

# Tamil dub of a YouTube URL, synthesized vocals only (no background):
python pipeline.py --input "https://youtu.be/XXXXXXXXXXX" --target-lang ta --no-tracks

# Force the source language and slow the delivery slightly:
python pipeline.py --input lecture.wav --source-lang en --target-lang te --speech-rate 0.9

# Clone a specific external reference voice instead of the source speaker:
python pipeline.py --input clip.mp4 --target-lang kn --ref-audio my_voice.wav
```

### Key flags (paper §2.3 features)
| Flag | Effect |
|------|--------|
| `--duration-align` / `--no-duration-align` | Lip-sync to source timestamps vs. sequential synthesis with a 1 s pause (default) |
| `--with-tracks` / `--no-tracks` | Mix under original music/effects (default) vs. vocals only |
| `--speech-rate` | Speaking rate 0.5–1.5× (non-aligned path) |
| `--ref-audio` | Use an external reference voice for cloning |
| `--source-lang` | Force source language (default: Whisper auto-detect) |
| `--resume` | Re-use an edited `transcript.json` (skip ASR/diarize/translate) |

### Editable transcript
After stages 3 and 4 the pipeline writes `transcript.json` in the working
directory (`runs/<input-stem>/` by default). You can hand-edit the
transcription or translation there and re-run with `--resume` to synthesize from
your edits — this is the paper's "editable interface."

---

## Outputs (under `runs/<input-stem>/`)
```
standard.wav                 # normalized input audio
separated/htdemucs/...       # vocals.wav + no_vocals.wav
transcript_pretranslation.json
transcript.json              # editable: speakers, timings, source + target text
refs/ref_<SPEAKER>.wav       # per-speaker zero-shot reference clips
synth/utt_XXXX_<SPEAKER>.wav # per-utterance synthesized speech
dubbed.wav | dubbed.mp4      # final dubbed media
```

---

## Not reproduced (out of scope for this code deliverable)
- The web GUI and session management (save/load projects).
- The "Base / Crisp / Balanced" audio-polish presets — a documented hook; add a
  post-filter in `dub/merge.py:generate_output` if you need them.
- The paper's exact in-house F5-TTS weights (proprietary — see TTS note above).

## Verification
```bash
# syntax / import smoke test (no model downloads)
python -c "import ast,glob; [ast.parse(open(f).read()) for f in glob.glob('**/*.py', recursive=True)]"

# end-to-end on a short clip (downloads models on first run)
python pipeline.py --input sample.mp4 --target-lang hi --duration-align
# then inspect runs/sample/transcript.json and runs/sample/dubbed.mp4
```
