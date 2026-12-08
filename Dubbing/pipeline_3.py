#!/usr/bin/env python3
"""End-to-end Indian-language dubbing pipeline (Raju & Konam, Interspeech 2025).

Runs the six stages in sequence:

    input -> [1] separate -> [2] asr -> [3] diarize -> [4] translate
          -> [5] tts -> [6] merge -> dubbed media

The annotated transcript is written to disk after diarization and after
translation, so it can be hand-edited between stages (the paper's editable
interface). Re-run with --resume to pick up those edits.

Example:
    python pipeline.py --input talk.mp4 --target-lang hi --duration-align
    python pipeline.py --input https://youtu.be/XXXX --target-lang ta --no-tracks
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import config
from dub import asr, demux, diarize, io_utils, merge, segment, separate, translate, tts
from dub.schema import AnnotatedTranscript


def log(msg: str) -> None:
    print(f"[dub] {msg}", flush=True)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True,
                   help="Path to the source VIDEO (audio is demuxed in Step 0); "
                        "an audio file or a URL (YouTube etc.) also works")
    p.add_argument("--target-lang", required=True, choices=config.SUPPORTED_LANGS,
                   help="Target language short code")
    p.add_argument("--source-lang", default=None, choices=config.SUPPORTED_LANGS,
                   help="Source language; omit to auto-detect with Whisper")
    p.add_argument("--workdir", default=None, help="Working directory (default: runs/<input-stem>)")
    p.add_argument("--output", default=None, help="Final output path (default: <workdir>/dubbed)")
    p.add_argument("--audio-out", default=None,
                   help="Where to write the demuxed/standardized audio "
                        "(default: <workdir>/standard.wav)")
    p.add_argument("--separated-out", default=None,
                   help="Directory for the source-separation output "
                        "(default: <workdir>/separated). Demucs writes stems to "
                        "<dir>/htdemucs/<stem>/{vocals,no_vocals}.wav")
    p.add_argument("--transcript-out", default=None,
                   help="Directory for the transcript files produced after "
                        "transcription (default: <workdir>). Writes "
                        "transcript_pretranslation.json and transcript.json there")

    # Feature toggles (paper section 2.3)
    align = p.add_mutually_exclusive_group()
    align.add_argument("--duration-align", dest="duration_align", action="store_true",
                       help="Place each utterance at its source start timestamp "
                            "(silence between utterances = source gap) (default)")
    align.add_argument("--no-duration-align", dest="duration_align", action="store_false",
                       help="Sequential synthesis with a 1 s pause between utterances")
    p.set_defaults(duration_align=True)

    tracks = p.add_mutually_exclusive_group()
    tracks.add_argument("--with-tracks", dest="with_tracks", action="store_true",
                        help="Mix dub under the original music/effects bed (default)")
    tracks.add_argument("--no-tracks", dest="with_tracks", action="store_false",
                        help="Output synthesized vocals only")
    p.set_defaults(with_tracks=True)

    p.add_argument("--speech-rate", type=float, default=1.0,
                   help=f"Speaking rate {config.SPEECH_RATE_MIN}-{config.SPEECH_RATE_MAX} (non-aligned path)")
    p.add_argument("--ref-audio", default=None,
                   help="Global external reference voice (overrides source-speaker cloning)")
    p.add_argument("--max-sec", type=float, default=12.0,
                   help="Split ASR segments longer than this many seconds before "
                        "diarization (12s = SPRING_F5 reference-clip limit: it clips "
                        "any ref over 12s, so segments <=12s keep audio/text matched)")
    p.add_argument("--resume", action="store_true",
                   help="Reuse an existing translated transcript.json (skips ASR/"
                        "diarize/translate; still re-runs demux + separation)")
    p.add_argument("--resume-tts", action="store_true",
                   help="Start straight at Step 5 (TTS): reuse the transcript AND the "
                        "separated stems from a previous run; skips steps 0-4 entirely")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    # ---- resolve working dirs ------------------------------------------- #
    src = args.input
    stem = Path(src).stem if not io_utils.is_url(src) else "url_input"
    workdir = Path(args.workdir) if args.workdir else config.DEFAULT_WORKDIR / stem
    workdir.mkdir(parents=True, exist_ok=True)
    output = Path(args.output) if args.output else workdir / "dubbed"
    # Transcript files (after the transcription stage) go here; default: workdir.
    transcript_dir = Path(args.transcript_out) if args.transcript_out else workdir
    transcript_dir.mkdir(parents=True, exist_ok=True)      # in case it's outside workdir
    transcript_json = transcript_dir / "transcript.json"

    log(f"device={config.DEVICE}  workdir={workdir}  target={config.lang_name(args.target_lang)}")

    # --resume-tts starts straight at Step 5: reuse the stems + transcript from a
    # previous run and skip demux / separation / ASR / diarize / translate.
    resume_at_tts = bool(args.resume_tts)
    if resume_at_tts and not transcript_json.exists():
        raise SystemExit(
            f"--resume-tts needs {transcript_json}; run the pipeline through "
            f"translation first (it writes transcript.json).")

    if not resume_at_tts:
        # ---- Step 0: Demux (video -> audio) ----------------------------- #
        if io_utils.is_url(src):
            log("downloading media ...")
            src = str(io_utils.download_media(src, workdir / "input"))
        # --audio-out may be a file (…/foo.wav) or a directory.
        if args.audio_out:
            ao = Path(args.audio_out)
            if args.audio_out.endswith(("/", "\\")) or ao.is_dir() or ao.suffix == "":
                audio_out = ao / f"{stem}.wav"      # directory → <input-stem>.wav inside it
            else:
                audio_out = ao                      # explicit file path
        else:
            audio_out = workdir / "standard.wav"
        audio_out.parent.mkdir(parents=True, exist_ok=True)

        is_video = io_utils.is_video(src)
        if is_video:
            log("[0/6] demux: extracting audio track from video ...")
            std_wav = demux.extract_audio(src, audio_out, config.SR_STANDARD)
        else:
            log("[0/6] standardizing input audio ...")
            std_wav = io_utils.to_standard_wav(src, audio_out, config.SR_STANDARD)

        # ---- Step 1: Source Separation ---------------------------------- #
        sep_out = Path(args.separated_out) if args.separated_out else workdir / "separated"
        sep_out.mkdir(parents=True, exist_ok=True)
        log("[1/6] source separation (demucs) ...")
        vocals_path, accompaniment_path = separate.separate(std_wav, sep_out)
        log(f"      vocals -> {vocals_path}")

        # 16 kHz mono vocals for ASR / diarization.
        vocals_16k = io_utils.to_standard_wav(vocals_path, workdir / "vocals_16k.wav", config.SR_VOCALS)

    # ---- Steps 2-4 (skipped when resuming) ------------------------------ #
    if resume_at_tts or (args.resume and transcript_json.exists()):
        log("resuming from existing transcript.json"
            + (" -> straight to Step 5 (TTS)" if resume_at_tts else ""))
        tr = AnnotatedTranscript.load(transcript_json)
        if resume_at_tts:
            # Reuse the stems recorded in the transcript; skip demux + separation.
            vocals_path = Path(tr.vocals_path)
            accompaniment_path = Path(tr.accompaniment_path)
            src, is_video = tr.media_path, tr.is_video
            for pth, name in [(vocals_path, "vocals"), (accompaniment_path, "accompaniment")]:
                if not Path(pth).exists():
                    raise SystemExit(
                        f"--resume-tts: {name} stem not found at {pth}; cannot skip "
                        f"separation. Run through separation first, or use --resume.")
        else:
            tr.vocals_path = str(vocals_path)
            tr.accompaniment_path = str(accompaniment_path)
    else:
        # Step 2: Transcription
        log("[2/6] ASR (whisper) ...")
        asr_out = asr.transcribe(vocals_16k, language=args.source_lang)
        source_lang = args.source_lang or asr_out["language"]
        if source_lang not in config.SUPPORTED_LANGS:
            log(f"WARNING: detected language {source_lang!r} not in supported set; "
                f"continuing but translation may fail.")
        log(f"      source language: {config.lang_name(source_lang)} ({source_lang})")

        # Persist the raw ASR transcript immediately (self-contained; does not
        # need diarization/translation). Lands in --transcript-out.
        asr_dump = {
            "media_path": str(src),
            "language": source_lang,
            "segments": [
                {
                    "start": s["start"],
                    "end": s["end"],
                    "text": s["text"],
                    "words": [asdict(w) for w in s.get("words", [])],
                }
                for s in asr_out["segments"]
            ],
        }
        asr_path = transcript_dir / "asr_transcript.json"
        asr_path.write_text(json.dumps(asr_dump, ensure_ascii=False, indent=2))
        log(f"      wrote ASR transcript -> {asr_path}")

        # Step 2b: Split any segment longer than max_sec (default 12s, SPRING_F5's
        # internal reference-clip limit) into sub-segments, so each own-clip
        # reference stays <=12s and is used whole -- its audio matches its text,
        # and it also stays well clear of the (22 - ref_seconds) chunking formula.
        n_before = len(asr_out["segments"])
        asr_out["segments"] = segment.split_long_segments(
            asr_out["segments"], max_sec=args.max_sec)
        n_after = len(asr_out["segments"])
        log(f"      segmentation: {n_before} -> {n_after} segments (max {args.max_sec:.1f}s)")

        seg_dump = {
            "media_path": str(src),
            "language": source_lang,
            "max_sec": args.max_sec,
            "segments": [
                {
                    "start": s["start"],
                    "end": s["end"],
                    "text": s["text"],
                    "words": [asdict(w) for w in s.get("words", [])],
                }
                for s in asr_out["segments"]
            ],
        }
        seg_path = transcript_dir / "asr_segmented.json"
        seg_path.write_text(json.dumps(seg_dump, ensure_ascii=False, indent=2))
        log(f"      wrote segmented transcript -> {seg_path}")

        # Step 3: Speaker Diarization + alignment (over the split segments)
        log("[3/6] speaker diarization (pyannote) ...")
        turns = diarize.diarize(vocals_16k)
        utterances = diarize.build_utterances(
            asr_out["segments"], turns, source_lang, args.target_lang)
        log(f"      {len(utterances)} utterances, "
            f"{len({u.speaker for u in utterances})} speaker(s)")

        tr = AnnotatedTranscript(
            media_path=str(src), source_lang=source_lang, target_lang=args.target_lang,
            utterances=utterances, vocals_path=str(vocals_path),
            accompaniment_path=str(accompaniment_path), is_video=is_video,
        )
        #print("tr.utterances@step333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333", tr.utterances)
        tr.save(transcript_dir / "transcript_pretranslation.json")

        # Step 4: Translation
        log("[4/6] translation (indictrans2) ...")
        translate.translate(tr.utterances, tr.source_lang, tr.target_lang)
        tr.save(transcript_json)
        log(f"      wrote editable transcript -> {transcript_json}")

    # ---- Step 5: Speech Synthesis --------------------------------------- #
    log("[5/6] zero-shot TTS (SPRING_F5) ...")
    vocals_audio, v_sr = io_utils.load_wav(vocals_path)
    if args.ref_audio:
        print("entering if")
        # Global external reference voice for every utterance.
        refs = {u.speaker: (args.ref_audio, "") for u in tr.utterances}
    else:
        # Per-utterance reference: each utterance is cloned from its OWN vocal
        # span [start, end] of vocals.wav (sets ref_audio_path/ref_text in place).
        tts.build_utterance_references(
            tr.utterances, vocals_audio, v_sr, workdir / "refs")
        refs = {}   # per-utterance refs live on each utterance (u.ref_audio_path), not here
        print("refs", refs)
    print("tr.utterances @step 555555555555555555555555555555555555555555555555555555555555555555555555555555555555555555555555555555 ", tr.utterances)    
    tts.synthesize(tr.utterances, refs, workdir / "synth")
    tr.save(transcript_json)

#     # ---- Step 6: Output Generation -------------------------------------- #
#     log("[6/6] merge + output generation ...")
#     final = merge.generate_output(
#         tr.utterances, output,
#         duration_align=args.duration_align,
#         with_tracks=args.with_tracks,
#         accompaniment_path=tr.accompaniment_path,
#         speech_rate=args.speech_rate,
#         source_media=str(src),
#         is_video=tr.is_video,
#     )
#     log(f"DONE -> {final}")
#     return 0


if __name__ == "__main__":
    sys.exit(main())
