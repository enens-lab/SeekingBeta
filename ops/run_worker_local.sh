#!/usr/bin/env bash
set -euo pipefail
# ==============================================================================
# Run one batch-worker job ON THIS BOX instead of RunPod (WORKER_RUNNER=local)
# ==============================================================================
# The job runs in the image RunPod builds (runpod/sports/Dockerfile) through
# runpod/sports/run_local.py, so the code path, the S3 exchange and the outputs
# are the same as on RunPod: inputs sync from s3://$S3_BUCKET, results go to
# frontend-boards/ (or options_archive/, artifacts/), and the calling ops script
# syncs, validates and installs them exactly as before. ops/lib_worker.sh calls
# this when .env has WORKER_RUNNER=local.
#
#   * image: built here on first use and whenever pythia_divination/ or
#     runpod/sports/ changes (tag = their git tree hashes); older tags are removed.
#   * memory: hard cap WORKER_MEMORY (default 10g, no swap), so a runaway export
#     is OOM-killed inside its own cgroup and never takes the web stack down (the
#     2026-06-20 outage). WORKER_CPUS (default 3 of 4) keeps the site responsive.
#   * one job at a time: flock on $WORKER_LOCK plus a fixed container name, so a
#     container orphaned by a killed shell still blocks the next job.
#   * S3 inputs persist in two docker volumes, like a warm RunPod worker, so each
#     job only pulls what changed.
#
# Usage:
#   ops/run_worker_local.sh '{"input":{"type":"health"}}'
#       one job; the handler's result JSON is the last line on stdout, logs on stderr
#   ops/run_worker_local.sh --cmd python scripts/ingest_options_archive.py
#       any command in /work/pythia_divination, on the compose network, with DATABASE_URL
#   ops/run_worker_local.sh --build
#       build the image only
# Exit: 0 = job ran (read "ok" in the JSON), 1 = handler raised, 2 = bad input,
#       3 = another job still running, 137 = OOM-killed at the memory cap.
# ==============================================================================
REPO="${SEEKINGBETA_REPO:-/home/ec2-user/seekingbeta}"
cd "$REPO"
set -a; [ -f .env ] && . ./.env; set +a

IMAGE="${WORKER_IMAGE:-seekingbeta-worker}"
NAME="${WORKER_CONTAINER:-seekingbeta-worker}"
MEM="${WORKER_MEMORY:-10g}"
CPUS="${WORKER_CPUS:-3}"
LOCK="${WORKER_LOCK:-/tmp/seekingbeta-worker.lock}"
LOCK_WAIT="${WORKER_LOCK_WAIT_SEC:-10800}"   # 3 h: the full options sweep takes ~2 h
NETWORK="${WORKER_NETWORK:-pythia-network}"  # docker-compose.yml networks.default.name
BUILD_LOG="${WORKER_BUILD_LOG:-$REPO/logs/worker_build.log}"

log() { echo "[worker-local] $(date -u +%FT%TZ) $*" >&2; }
fail_json() { python3 -c 'import json,sys; print(json.dumps({"ok": False, "error": sys.argv[1]}))' "$1"; }

image_tag() {
  local tag
  tag="$(git rev-parse --short=10 HEAD:pythia_divination)-$(git rev-parse --short=10 HEAD:runpod/sports)"
  # Local edits under the build inputs: always rebuild (the layer cache keeps it quick).
  git diff --quiet HEAD -- pythia_divination runpod/sports .dockerignore || tag="$tag-dirty"
  echo "$tag"
}

ensure_image() {
  TAG="$(image_tag)"
  if [[ "$TAG" != *-dirty ]] && docker image inspect "$IMAGE:$TAG" >/dev/null 2>&1; then
    return 0
  fi
  log "building $IMAGE:$TAG (runpod/sports/Dockerfile, context = repo root; log: $BUILD_LOG)"
  mkdir -p "$(dirname "$BUILD_LOG")"
  if ! docker build -f runpod/sports/Dockerfile -t "$IMAGE:$TAG" . > "$BUILD_LOG" 2>&1; then
    tail -n 30 "$BUILD_LOG" >&2
    log "image build FAILED"
    return 1
  fi
  docker image ls "$IMAGE" --format '{{.Repository}}:{{.Tag}}' | grep -vx "$IMAGE:$TAG" \
    | xargs -r docker rmi >/dev/null 2>&1 || true
  log "built $IMAGE:$TAG"
}

# Values come from the exported environment (.env above), so no secret ever sits on
# a docker command line where `ps` would show it.
export AWS_REGION="${AWS_REGION:-us-east-1}" AWS_DEFAULT_REGION="${AWS_REGION:-us-east-1}"
export S3_BUCKET="${S3_BUCKET:-pythia-ml-artifacts}"
ENV_ARGS=(-e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY -e AWS_REGION -e AWS_DEFAULT_REGION -e S3_BUCKET)
# Extra worker knobs to pass through (space-separated names, e.g. "SPORTS_EXPORT_TIMEOUT_SEC MLB_UPCOMING_BOARD_DAYS").
for v in ${WORKER_PASS_ENV:-}; do ENV_ARGS+=(-e "$v"); done

case "${1:-}" in
  --build)
    ensure_image
    exit 0;;
  --cmd)
    shift
    [ "$#" -gt 0 ] || { log "--cmd needs a command"; exit 2; }
    ensure_image
    export DATABASE_URL="${WORKER_DATABASE_URL:-postgresql://${POSTGRES_USER:-postgres}:${POSTGRES_PASSWORD:-pythia_secret}@postgres:5432/${POSTGRES_DB:-pythia}}"
    docker rm -f "$NAME-cmd" >/dev/null 2>&1 || true
    exec docker run --rm --name "$NAME-cmd" --network "$NETWORK" --memory 4g --memory-swap 4g \
      "${ENV_ARGS[@]}" -e DATABASE_URL -w /work/pythia_divination "$IMAGE:$TAG" "$@";;
  "")
    log "usage: ops/run_worker_local.sh '<job json>' | --cmd <command...> | --build"
    exit 2;;
esac

BODY="$1"
ensure_image || { fail_json "worker image build failed (see $BUILD_LOG)"; exit 1; }

exec 9>"$LOCK"
if ! flock -w "$LOCK_WAIT" 9; then
  log "another worker job still holds $LOCK after ${LOCK_WAIT}s"
  fail_json "worker busy: lock held for ${LOCK_WAIT}s"
  exit 3
fi
if [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null || true)" = "true" ]; then
  log "container $NAME is still running (orphaned by a killed shell?); waiting up to ${LOCK_WAIT}s"
  if ! timeout "$LOCK_WAIT" docker wait "$NAME" >/dev/null 2>&1; then
    fail_json "worker busy: container $NAME still running"
    exit 3
  fi
fi
docker rm -f "$NAME" >/dev/null 2>&1 || true

OUT="$(mktemp)"
cleanup() { rm -f "$OUT"; }
stop_container() { log "signal: stopping $NAME"; docker stop -t 20 "$NAME" >/dev/null 2>&1 || true; cleanup; exit 143; }
trap cleanup EXIT
trap stop_container INT TERM HUP

JTYPE="$(printf '%s' "$BODY" | python3 -c 'import json,sys; d=json.load(sys.stdin); print((d.get("input", d) or {}).get("type", "sports_export"))' 2>/dev/null || echo '?')"
log "job type=$JTYPE image=$IMAGE:$TAG memory=$MEM cpus=$CPUS"
START=$(date +%s)
# Background + wait, so a TERM to this script (cron timeout, killed SSH) reaches the
# trap and stops the container instead of orphaning it.
docker run --rm --name "$NAME" \
  --memory "$MEM" --memory-swap "$MEM" --cpus "$CPUS" --shm-size 1g \
  "${ENV_ARGS[@]}" \
  -v seekingbeta_worker_sports_data:/work/pythia_divination/data/sports \
  -v seekingbeta_worker_artifacts:/work/pythia_divination/artifacts \
  "$IMAGE:$TAG" python -u /work/run_local.py "$BODY" > "$OUT" &
RC=0; wait $! || RC=$?
log "job type=$JTYPE finished rc=$RC in $(( $(date +%s) - START ))s"

RESULT="$(tail -n 1 "$OUT")"
if [ -z "$RESULT" ]; then
  if [ "$RC" -eq 137 ]; then
    RESULT="$(fail_json "worker OOM-killed at the ${MEM} memory cap")"
  else
    RESULT="$(fail_json "worker exited rc=$RC without a result")"
  fi
fi
printf '%s\n' "$RESULT"
exit "$RC"
