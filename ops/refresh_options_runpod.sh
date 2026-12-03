#!/usr/bin/env bash
set -euo pipefail
# ==============================================================================
# Options-features archive via RunPod serverless (replaces the on-box nightly sweep)
# ==============================================================================
# Triggers the RunPod options-archive worker (same endpoint as sports; type
# "options_archive"), waits for it, then ingests the day's parquet from S3 into
# Postgres. The worker snapshots the options features + writes parquet to
# s3://$S3_BUCKET/options_archive/dt=<date>/; this side (in the divination
# container, which has DATABASE_URL) upserts it into options_features_daily.
#
# This offloads the ~90 min / multi-GB nightly sweep off the EC2 box. The worker
# defaults to yfinance (Black-Scholes greeks) since it has no Schwab token; set a
# token + QUANT_OPTIONS_SOURCE=schwab on the endpoint for real greeks.
#
# IMPORTANT: when you switch to this, DISABLE the on-box archive so they don't
# both write Postgres — set OPTIONS_ARCHIVE_ENABLED=false in .env and recreate
# divination-api.
#
# Requires in .env: S3_BUCKET, AWS creds, and RUNPOD_API_KEY + RUNPOD_SPORTS_ENDPOINT_ID
# or WORKER_RUNNER=local (the sweep AND the ingest then run on this box in the worker
# image, see ops/run_worker_local.sh; no divination image needed).
# Usage:
#   ops/refresh_options_runpod.sh                  # full universe
#   ops/refresh_options_runpod.sh '["AAPL","MSFT"]'  # subset (testing)
# ==============================================================================
REPO="${SEEKINGBETA_REPO:-/home/ec2-user/seekingbeta}"
cd "$REPO"
set -a; [ -f .env ] && . ./.env; set +a
. "$REPO/ops/lib_worker.sh"
DC="docker compose"; $DC version >/dev/null 2>&1 || DC="docker-compose"
TICKERS_JSON="${1:-null}"
POLL_MAX="${RUNPOD_OPTIONS_POLL_MAX:-260}"   # 260 * 30s ≈ 2.1h ceiling (full-universe sweep; RunPod only)

if [ "$TICKERS_JSON" = "null" ]; then
  BODY='{"input":{"type":"options_archive"}}'
else
  BODY="{\"input\":{\"type\":\"options_archive\",\"tickers\":$TICKERS_JSON}}"
fi
echo "[runpod-options] $(date -u +%FT%TZ) submitting options_archive (tickers=$TICKERS_JSON, runner=${WORKER_RUNNER:-runpod})"
worker_job runpod-options "$BODY" "$POLL_MAX"
[ "$WORKER_STATUS" = "COMPLETED" ] || { echo "[runpod-options] job ${WORKER_STATUS:-not completed}: ${WORKER_STATUS_JSON:0:3000}"; exit 1; }
printf '%s' "$WORKER_STATUS_JSON" | python3 -m json.tool 2>/dev/null | tail -25 || true
# The handler stamps the parquet with the UTC date at job start. Ingest THAT date:
# the ingest may wait for the worker lock and start after midnight UTC. No parquet
# is written when ok is false, so stop there.
read -r JOB_OK TRADE_DATE < <(printf '%s' "$WORKER_STATUS_JSON" | python3 -c '
import json, sys
o = json.load(sys.stdin).get("output") or {}
print("1" if o.get("ok") is True else "0", o.get("trade_date") or "-")' 2>/dev/null || echo "0 -")
if [ "$JOB_OK" != "1" ] || [ "$TRADE_DATE" = "-" ]; then
  echo "[runpod-options] job finished without a parquet (ok=false or no trade_date); skipping the ingest"
  exit 1
fi

# Run the ingest in a one-off divination container with the HOST repo mounted, so it
# uses the current scripts/ (not the baked image, which predates this script) while
# still being on the compose network (DATABASE_URL=postgres:5432 resolves) with the
# service env (.env: DATABASE_URL, AWS creds, S3_BUCKET).
if [ "${WORKER_RUNNER:-runpod}" = "local" ]; then
  # The web box has no divination image any more; the worker image carries the same
  # divination code + deps, and --cmd joins it to the compose network with DATABASE_URL.
  echo "[runpod-options] ingest dt=$TRADE_DATE parquet -> Postgres (worker image on the compose network)"
  "$REPO/ops/run_worker_local.sh" --cmd python scripts/ingest_options_archive.py "$TRADE_DATE"
else
  echo "[runpod-options] ingest dt=$TRADE_DATE parquet -> Postgres (one-off divination container, host repo mounted)"
  $DC run --rm -T -v "$REPO":/work -w /work/pythia_divination divination-api \
    python scripts/ingest_options_archive.py "$TRADE_DATE"
fi
echo "[runpod-options] $(date -u +%FT%TZ) done"
