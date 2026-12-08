#!/usr/bin/env bash
# Launch the dubbing-pipeline web UI.
#
# Runs uvicorn from the `dub` conda env (the same env that runs pipeline_2.py)
# with this directory as the working dir so `app:app` resolves. The pipeline is
# imported from ../latest at runtime.
#
# Env overrides:
#   UI_PORT       port to serve on            (default 8000)
#   UI_JOBS_DIR   where uploads/output go     (default /workspace/Sougata/Dubbing/ui_jobs)
#   DUB_ENV       conda env name              (default dub)
set -euo pipefail

cd "$(dirname "$0")"

PORT="${UI_PORT:-9050}"
ENV_NAME="${DUB_ENV:-dub}"

# Make sure the UI's own deps are present in the env.
#   conda run -n "$ENV_NAME" pip install fastapi uvicorn python-multipart

echo "[ui] serving on http://0.0.0.0:${PORT}  (env=${ENV_NAME})"
echo "[ui] jobs dir: ${UI_JOBS_DIR:-/workspace/Sougata/Dubbing/ui_jobs}"

exec conda run --no-capture-output -n "$ENV_NAME" \
  uvicorn app:app --host 0.0.0.0 --port "${PORT}"
