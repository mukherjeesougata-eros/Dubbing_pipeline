#!/usr/bin/env python3
"""FastAPI web UI for the Indian-language dubbing pipeline.

This is a thin wrapper around ``pipeline_2.py``: it collects the same options the
CLI takes from a web form, then calls ``pipeline_2.main(argv)`` in a background
thread -- no pipeline logic is duplicated here. The pipeline's ``[dub]`` / print
output is captured and streamed to the browser over Server-Sent Events, and the
final ``dubbed.{mp4,wav}`` is served back for playback / download.

Run it from the `dub` conda env (see run_ui.sh):

    uvicorn app:app --host 0.0.0.0 --port 8000

Only the UI code lives in this directory. All runtime artifacts (uploads and the
dubbed output) are written to ``UI_JOBS_DIR`` (default
``/workspace/Sougata/Dubbing/ui_jobs``), never inside this folder or ``latest/``.
"""
from __future__ import annotations

import json
import os
import queue
import sys
import threading
import traceback
import uuid
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, UploadFile, File
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

# --------------------------------------------------------------------------- #
# Paths: make the pipeline importable, keep artifacts out of this directory.
# --------------------------------------------------------------------------- #
UI_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = UI_DIR.parent / "latest"          # .../Dubbing_pipeline/latest
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

# Where uploads + dubbed output go. Deliberately OUTSIDE ui/ and latest/.
JOBS_ROOT = Path(os.getenv("UI_JOBS_DIR", "/workspace/Sougata/Dubbing/ui_jobs"))
JOBS_ROOT.mkdir(parents=True, exist_ok=True)

INDEX_HTML = UI_DIR / "index.html"

# Fallback language map if `config` can't be imported at startup (e.g. heavy
# deps missing on the host serving the page). Kept in sync with config.LANGUAGES.
_FALLBACK_LANGS = {
    "en": "English", "bn": "Bengali", "gu": "Gujarati", "hi": "Hindi",
    "kn": "Kannada", "ml": "Malayalam", "mr": "Marathi", "pa": "Punjabi",
    "ta": "Tamil", "te": "Telugu", "ur": "Urdu", "ne": "Nepali",
    "as": "Assamese", "brx": "Bodo", "ks": "Kashmiri", "kok": "Konkani",
    "mai": "Maithili", "mni": "Manipuri", "or": "Odia", "sa": "Sanskrit",
    "sat": "Santali", "sd": "Sindhi", "doi": "Dogri",
}

# Which languages each dropdown offers (codes must exist in config.LANGUAGES).
#  * SOURCE: must be transcribable by Whisper AND translatable-from by
#    IndicTrans2 -> originals + Urdu + Nepali. (Sinhala dropped: not an
#    IndicTrans2 language, so it can't be translated from.)
#  * TARGET: must be translatable-to by IndicTrans2 AND synthesizable by
#    SPRING_F5 -> originals + the extended Indic set. (Rajasthani dropped:
#    SPRING_F5 can say it but IndicTrans2 can't translate to it.)
_ORIGINAL = ["en", "bn", "gu", "hi", "kn", "ml", "mr", "pa", "ta", "te"]
SOURCE_CODES = _ORIGINAL + ["ur", "ne"]
TARGET_CODES = _ORIGINAL + [
    "ur", "ne", "as", "brx", "ks", "kok", "mai", "mni", "or", "sa",
    "sat", "sd", "doi",
]

app = FastAPI(title="Zero-Shot Indic Dubbing UI")

# --------------------------------------------------------------------------- #
# Job registry + single-run guard (one GPU job at a time).
# --------------------------------------------------------------------------- #
_jobs: dict[str, dict] = {}
_run_lock = threading.Lock()            # held for the duration of a pipeline run
_pipeline_mod = None                    # lazily imported pipeline_2 module
_pipeline_import_lock = threading.Lock()


def _get_pipeline():
    """Import pipeline_2 on first use so the page still loads if import is slow."""
    global _pipeline_mod
    if _pipeline_mod is None:
        with _pipeline_import_lock:
            if _pipeline_mod is None:
                import pipeline_2  # noqa: WPS433  (import inside function is intentional)
                _pipeline_mod = pipeline_2
    return _pipeline_mod


def _lang_names() -> dict[str, str]:
    """Full {code: display name} map, from config when importable."""
    try:
        import config
        return {code: name for code, (name, _tag) in config.LANGUAGES.items()}
    except Exception:
        return dict(_FALLBACK_LANGS)


def _menu(codes: list[str], names: dict[str, str]) -> dict[str, str]:
    """Ordered {code: name} for the given codes, skipping any the map lacks."""
    return {c: names[c] for c in codes if c in names}


class _QueueWriter:
    """File-like object: splits writes into lines and pushes them onto a queue.

    Also echoes to the real stdout so the server console still shows progress.
    """

    def __init__(self, q: "queue.Queue", echo) -> None:
        self._q = q
        self._echo = echo
        self._buf = ""

    def write(self, s: str) -> int:
        try:
            self._echo.write(s)
        except Exception:
            pass
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._q.put({"type": "log", "line": line})
        return len(s)

    def flush(self) -> None:
        if self._buf:
            self._q.put({"type": "log", "line": self._buf})
            self._buf = ""


def _find_result(workdir: Path) -> Path | None:
    for name in ("dubbed.mp4", "dubbed.wav"):
        p = workdir / name
        if p.exists():
            return p
    # Fallback: any dubbed.* the pipeline produced.
    hits = sorted(workdir.glob("dubbed.*"))
    return hits[0] if hits else None


def _worker(job_id: str, argv: list[str], workdir: Path) -> None:
    job = _jobs[job_id]
    q = job["queue"]
    orig_out, orig_err = sys.stdout, sys.stderr
    writer = _QueueWriter(q, orig_out)
    try:
        pipe = _get_pipeline()
        sys.stdout = writer
        sys.stderr = writer
        q.put({"type": "log", "line": f"[ui] launching pipeline: {' '.join(argv)}"})
        rc = pipe.main(argv)
        writer.flush()
        result = _find_result(workdir)
        if rc == 0 and result is not None:
            job["status"] = "done"
            job["result"] = str(result)
            q.put({"type": "done", "result_url": f"/api/result/{job_id}",
                   "filename": result.name})
        else:
            job["status"] = "error"
            msg = (f"pipeline returned {rc} and no dubbed output was found"
                   if result is None else f"pipeline returned {rc}")
            q.put({"type": "error", "message": msg})
    except Exception as exc:  # noqa: BLE001  (surface any failure to the browser)
        writer.flush()
        job["status"] = "error"
        q.put({"type": "log", "line": traceback.format_exc()})
        q.put({"type": "error", "message": str(exc)})
    finally:
        sys.stdout = orig_out
        sys.stderr = orig_err
        q.put(None)                 # sentinel: closes the SSE stream
        _run_lock.release()


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    if not INDEX_HTML.exists():
        raise HTTPException(500, "index.html missing next to app.py")
    return HTMLResponse(INDEX_HTML.read_text(encoding="utf-8"))


@app.get("/api/config")
def api_config() -> JSONResponse:
    names = _lang_names()
    return JSONResponse({
        "source_languages": _menu(SOURCE_CODES, names),
        "target_languages": _menu(TARGET_CODES, names),
        "defaults": {
            "target_lang": "hi",
            "duration_align": True,
            "with_tracks": True,
            "speech_rate": 1.0,
            "max_sec": 12.0,
        },
        "speech_rate_min": 0.5,
        "speech_rate_max": 1.5,
    })


@app.post("/api/run")
async def api_run(
    target_lang: str = Form(...),
    source_lang: str = Form(""),          # "" => auto-detect
    url: str = Form(""),
    duration_align: bool = Form(True),
    with_tracks: bool = Form(True),
    speech_rate: float = Form(1.0),
    max_sec: float = Form(12.0),
    media: UploadFile | None = File(None),
    ref_audio: UploadFile | None = File(None),
) -> JSONResponse:
    # Enforce one run at a time (single GPU; stdout redirect is process-global).
    if not _run_lock.acquire(blocking=False):
        raise HTTPException(409, "Pipeline is busy with another job. Try again when it finishes.")

    try:
        if not url and (media is None or not media.filename):
            raise HTTPException(400, "Provide either an uploaded media file or a URL.")

        job_id = uuid.uuid4().hex[:12]
        workdir = JOBS_ROOT / job_id
        workdir.mkdir(parents=True, exist_ok=True)

        # Resolve the --input source.
        if media is not None and media.filename:
            suffix = Path(media.filename).suffix or ".mp4"
            in_path = workdir / f"input{suffix}"
            in_path.write_bytes(await media.read())
            input_arg = str(in_path)
        else:
            input_arg = url.strip()

        argv = [
            "--input", input_arg,
            "--target-lang", target_lang,
            "--workdir", str(workdir),
            "--output", str(workdir / "dubbed"),
            "--speech-rate", str(speech_rate),
            "--max-sec", str(max_sec),
        ]
        if source_lang:
            argv += ["--source-lang", source_lang]
        argv += ["--duration-align"] if duration_align else ["--no-duration-align"]
        argv += ["--with-tracks"] if with_tracks else ["--no-tracks"]

        if ref_audio is not None and ref_audio.filename:
            ref_path = workdir / f"ref{Path(ref_audio.filename).suffix or '.wav'}"
            ref_path.write_bytes(await ref_audio.read())
            argv += ["--ref-audio", str(ref_path)]

        _jobs[job_id] = {
            "queue": queue.Queue(),
            "status": "running",
            "workdir": str(workdir),
            "result": None,
        }
        threading.Thread(
            target=_worker, args=(job_id, argv, workdir), daemon=True,
        ).start()
        return JSONResponse({"job_id": job_id})
    except HTTPException:
        _run_lock.release()
        raise
    except Exception as exc:  # noqa: BLE001
        _run_lock.release()
        raise HTTPException(500, f"failed to start job: {exc}")


@app.get("/api/stream/{job_id}")
def api_stream(job_id: str) -> StreamingResponse:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "unknown job")
    q: "queue.Queue" = job["queue"]

    def gen():
        while True:
            try:
                item = q.get(timeout=15)
            except queue.Empty:
                yield ": keepalive\n\n"   # comment line keeps the connection open
                continue
            if item is None:
                yield "data: {\"type\": \"end\"}\n\n"
                break
            yield f"data: {json.dumps(item)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})


@app.get("/api/result/{job_id}")
def api_result(job_id: str, download: bool = False) -> FileResponse:
    job = _jobs.get(job_id)
    if job is None or not job.get("result"):
        raise HTTPException(404, "result not ready")
    path = Path(job["result"])
    if not path.exists():
        raise HTTPException(404, "result file missing")
    media_type = "video/mp4" if path.suffix == ".mp4" else "audio/wav"
    return FileResponse(
        path,
        media_type=media_type,
        filename=f"dubbed{path.suffix}" if download else None,
    )


@app.get("/api/status/{job_id}")
def api_status(job_id: str) -> JSONResponse:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "unknown job")
    return JSONResponse({
        "status": job["status"],
        "result_url": f"/api/result/{job_id}" if job.get("result") else None,
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("UI_PORT", "8000")))
