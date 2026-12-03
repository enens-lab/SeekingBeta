#!/usr/bin/env bash
set -euo pipefail
# ==============================================================================
# Model training via RunPod serverless (worker #3) — CPU, same endpoint as sports.
# ==============================================================================
# Triggers the RunPod 'train' job, waits for it, then pulls the freshly-trained
# artifacts from S3 to the box and restarts divination so /predict serves them.
# The worker runs `python -m models.train`, writes artifacts to S3
# (artifacts/artifacts/), and never touches Postgres (dummy DATABASE_URL, Yahoo data).
#
# Requires in .env: S3_BUCKET, AWS creds, and RUNPOD_API_KEY + RUNPOD_SPORTS_ENDPOINT_ID
# or WORKER_RUNNER=local (training then runs on this box in the worker image).
# Usage:
#   ops/train_runpod.sh                                   # --all
#   ops/train_runpod.sh '{"model":"lstm_5d","task":"classifier"}'
#   ops/train_runpod.sh '{"all":true,"tickers":["AAPL","MSFT"]}'
# ==============================================================================
REPO="${SEEKINGBETA_REPO:-/home/ec2-user/seekingbeta}"
cd "$REPO"
set -a; [ -f .env ] && . ./.env; set +a
. "$REPO/ops/lib_worker.sh"
BUCKET="${S3_BUCKET:-seekingbeta-ml-artifacts-555336569511}"
REGION="${AWS_REGION:-us-west-2}"
DC="docker compose"; $DC version >/dev/null 2>&1 || DC="docker-compose"
# NOTE: don't put the JSON default inline in ${1:-...} — bash matches the default's
# first '}' as the end of the expansion and appends a stray '}', corrupting the JSON
# when an arg IS passed. Set it in two steps instead.
SPEC="${1:-}"
[ -z "$SPEC" ] && SPEC='{"all":true}'
POLL_MAX="${RUNPOD_TRAIN_POLL_MAX:-150}"   # 150 * 30s = 75 min ceiling (RunPod only)

BODY=$(python3 -c 'import sys,json; d=json.loads(sys.argv[1]); d["type"]="train"; print(json.dumps({"input":d}))' "$SPEC")
echo "[runpod-train] $(date -u +%FT%TZ) submitting: $BODY"
worker_job runpod-train "$BODY" "$POLL_MAX"
[ "$WORKER_STATUS" = "COMPLETED" ] || { echo "[runpod-train] job ${WORKER_STATUS:-not completed}: ${WORKER_STATUS_JSON:0:3000}"; exit 1; }
printf '%s' "$WORKER_STATUS_JSON" | python3 -m json.tool 2>/dev/null | tail -30 || true
# The handler returns normally (COMPLETED) for handled failures too: sync failed,
# models.train failed, no artifacts produced, upload failed. Check "ok".
if ! printf '%s' "$WORKER_STATUS_JSON" | python3 -c 'import json,sys; sys.exit(0 if (json.load(sys.stdin).get("output") or {}).get("ok") is True else 1)' 2>/dev/null; then
  echo "[runpod-train] training reported ok=false; not pulling artifacts"
  exit 1
fi

echo "[runpod-train] pull retrained artifacts -> box (pythia_divination/artifacts)"
# --exact-timestamps is REQUIRED: `aws s3 sync` (S3->local) ignores same-sized files
# by default, and a retrained model.joblib is often the same byte size as the old one,
# so without this the new model is silently NOT pulled and the box keeps serving stale.
aws s3 sync "s3://$BUCKET/artifacts/artifacts/" pythia_divination/artifacts/ \
  --region "$REGION" --exact-timestamps --only-show-errors
# Since 2026-09-19 the web box runs no divination container (stock predictions are
# the daily sweep, which syncs artifacts from S3 itself); restart it only if it runs.
if docker ps --format '{{.Names}}' | grep -qx pythia-divination; then
  $DC up -d --no-deps divination-api 2>&1 | tail -2
else
  echo "[runpod-train] no divination container running; the next stock sweep picks the artifacts up from S3"
fi
echo "[runpod-train] $(date -u +%FT%TZ) done"
