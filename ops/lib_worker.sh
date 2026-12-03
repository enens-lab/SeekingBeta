# shellcheck shell=bash
# ==============================================================================
# Sourced by ops/refresh_*_runpod.sh and ops/train_runpod.sh (needs $REPO set).
# ==============================================================================
# worker_job runs one batch job either on the RunPod serverless endpoint (the
# default) or on this box in the same image (WORKER_RUNNER=local in .env, see
# ops/run_worker_local.sh), and leaves the same RunPod-shaped result either way:
#
#   WORKER_STATUS       COMPLETED | FAILED | CANCELLED | TIMED_OUT, or the last
#                       polled status if RunPod polling ran out
#   WORKER_STATUS_JSON  {"status": ..., "output": {<the handler's return value>}}
#
# so each caller keeps its own post-processing (sync, validate, install).
#
# Usage: worker_job <log-tag> <request-body-json> [runpod-poll-max]
# ==============================================================================

worker_job() {
  local tag="$1" body="$2" poll_max="${3:-120}"
  WORKER_STATUS=""; WORKER_STATUS_JSON=""
  if [ "${WORKER_RUNNER:-runpod}" = "local" ]; then
    _worker_job_local "$tag" "$body"
  else
    _worker_job_runpod "$tag" "$body" "$poll_max"
  fi
}

_worker_job_local() {
  local tag="$1" body="$2" out rc=0 result
  echo "[$tag] $(date -u +%FT%TZ) running the job on this box (WORKER_RUNNER=local)"
  out="$(mktemp)"
  "$REPO/ops/run_worker_local.sh" "$body" > "$out" || rc=$?
  result="$(tail -n 1 "$out")"; rm -f "$out"
  if ! printf '%s' "$result" | python3 -c 'import json,sys; json.load(sys.stdin)' 2>/dev/null; then
    result="$(python3 -c 'import json,sys; print(json.dumps({"ok": False, "error": sys.argv[1]}))' "local worker exited rc=$rc with no result")"
  fi
  # rc 0 = the handler returned (RunPod COMPLETED, even when it reports ok=false);
  # anything else = it raised, was OOM-killed or never started (RunPod FAILED).
  if [ "$rc" -eq 0 ]; then WORKER_STATUS=COMPLETED; else WORKER_STATUS=FAILED; fi
  WORKER_STATUS_JSON="$(python3 -c 'import json,sys; print(json.dumps({"status": sys.argv[1], "output": json.loads(sys.argv[2])}))' "$WORKER_STATUS" "$result")"
  echo "  status=$WORKER_STATUS (rc=$rc)"
}

_worker_job_runpod() {
  local tag="$1" body="$2" poll_max="$3" base resp job_id st="" i interval
  : "${RUNPOD_API_KEY:?set RUNPOD_API_KEY in .env (or WORKER_RUNNER=local to run jobs on this box)}"
  : "${RUNPOD_SPORTS_ENDPOINT_ID:?set RUNPOD_SPORTS_ENDPOINT_ID in .env (or WORKER_RUNNER=local)}"
  base="https://api.runpod.ai/v2/${RUNPOD_SPORTS_ENDPOINT_ID}"
  interval="${RUNPOD_POLL_INTERVAL_SEC:-30}"
  resp="$(curl -s -X POST "$base/run" -H "Authorization: Bearer $RUNPOD_API_KEY" \
    -H "Content-Type: application/json" -d "$body")"
  job_id="$(printf '%s' "$resp" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("id", ""))' 2>/dev/null || true)"
  [ -n "$job_id" ] || { echo "[$tag] no job id; response: $resp"; return 1; }
  echo "[$tag] job id: $job_id; polling every ${interval}s..."
  for i in $(seq 1 "$poll_max"); do
    sleep "$interval"
    st="$(curl -s "$base/status/$job_id" -H "Authorization: Bearer $RUNPOD_API_KEY")"
    WORKER_STATUS="$(printf '%s' "$st" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("status", ""))' 2>/dev/null || true)"
    echo "  [$i] status=$WORKER_STATUS"
    case "$WORKER_STATUS" in
      COMPLETED|FAILED|CANCELLED|TIMED_OUT) WORKER_STATUS_JSON="$st"; return 0;;
    esac
  done
  echo "[$tag] still ${WORKER_STATUS:-unknown} after $((interval * poll_max))s; giving up"
  WORKER_STATUS_JSON="$st"
}
