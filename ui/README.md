# Dubbing pipeline — Web UI

A small FastAPI + HTML front-end for the zero-shot Indic dubbing pipeline. It is
a thin wrapper around `../latest/pipeline_2.py`: the form collects the same
options the CLI takes, then the server calls `pipeline_2.main(argv)` in a
background thread and streams the `[dub]` log lines to the browser live. The
dubbed `.mp4` / `.wav` is served back for playback and download.

Only UI code lives here. Uploads and dubbed output are written **outside** this
folder (default `/workspace/Sougata/Dubbing/ui_jobs/<job_id>/`).

## Files
| File | Role |
|------|------|
| `app.py` | FastAPI backend: routes, job runner, SSE log stream, result serving |
| `index.html` | Single-page UI (vanilla JS) |
| `run_ui.sh` | Launch uvicorn in the `dub` conda env |

## Requirements
The UI needs three extra packages in the **same** env that runs the pipeline
(`dub`), on top of the pipeline's own deps:

```bash
conda run -n dub pip install fastapi uvicorn python-multipart
```

## Run
```bash
./run_ui.sh
# then open http://<host>:8000
```

Environment overrides:

| Var | Default | Meaning |
|-----|---------|---------|
| `UI_PORT` | `8000` | Port to serve on |
| `UI_JOBS_DIR` | `/workspace/Sougata/Dubbing/ui_jobs` | Where uploads + output go |
| `DUB_ENV` | `dub` | conda env name used by `run_ui.sh` |

## How options map to the CLI
| Form field | `pipeline_2.py` arg |
|------------|---------------------|
| Media file / URL | `--input` |
| Target language | `--target-lang` |
| Source language (blank = auto) | `--source-lang` (omitted when blank) |
| Duration align | `--duration-align` / `--no-duration-align` |
| Keep music bed | `--with-tracks` / `--no-tracks` |
| Speech rate | `--speech-rate` |
| Max segment seconds | `--max-sec` |
| Reference voice | `--ref-audio` |
| (always set by UI) | `--workdir <job dir>`, `--output <job dir>/dubbed` |

## Notes / limitations
- **One job at a time.** The server redirects the pipeline's `stdout` to capture
  logs, which is process-global, and the box has a single GPU — so a second
  submit returns *"Pipeline is busy"* until the first finishes.
- The progress bar is driven by parsing the pipeline's `[n/6]` stage markers.
- `pipeline_2` (and all its heavy deps: torch, demucs, whisper, …) is imported
  lazily on the first run, so the page itself loads instantly.
- Bind to `0.0.0.0` only on a trusted network; there is no auth.
