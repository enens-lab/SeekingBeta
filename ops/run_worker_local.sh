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
#   * one thing at a time: build, prune, job and --cmd all run under one flock
#     ($WORKER_LOCK). Containers have fixed names, and whoever holds the lock first
#     clears a container left behind by a killed shell (waiting out its ceiling),
#     so two containers never stack up.
#   * image: built here on first use and whenever what the image COPYs changes
#     (tag = git tree hashes of pythia_divination/ and runpod/sports/ + the
#     .dockerignore blob; "-dirty" when those paths have local edits); older tags
#     and dangling rebuilds are removed.
#   * memory: hard cap WORKER_MEMORY (default 10g, no swap), so a runaway export
#     is OOM-killed inside its own cgroup and never takes the web stack down (the
#     2026-06-20 outage). WORKER_CPUS (default 3 of 4) keeps the site responsive.
#   * time: each job type has a ceiling (WORKER_TIMEOUT_SEC overrides), standing
#     in for the RunPod endpoint's execution timeout, so a wedged job cannot hold
#     the lock and starve the next cron jobs. Builds and --cmd have ceilings too.
#     Containers run with --init: python as PID 1 ignores SIGTERM.
#   * S3 inputs persist in two docker volumes, like a warm RunPod worker, so each
#     job only pulls what changed.
#
# Usage:
#   ops/run_worker_local.sh '{"input":{"type":"health"}}'
#       one job; the handler's result JSON is the last line on stdout, logs on stderr
#   ops/run_worker_local.sh --cmd python scripts/ingest_options_archive.py 2026-12-03
#       any command in /work/pythia_divination, on the compose network, with DATABASE_URL
#   ops/run_worker_local.sh --build
#       build the image only
# Exit: 0 = job ran (read "ok" in the JSON), 1 = handler raised or build failed,
#       2 = bad input, 3 = another job still running, 124 = hit its time ceiling,
#       137 = OOM-killed at the memory cap.
# ==============================================================================
REPO="${SEEKINGBETA_REPO:-/home/ec2-user/seekingbeta}"
cd "$REPO"
set -a; [ -f .env ] && . ./.env; set +a

IMAGE="${WORKER_IMAGE:-seekingbeta-worker}"
NAME="${WORKER_CONTAINER:-seekingbeta-worker}"
MEM="${WORKER_MEMORY:-10g}"
CPUS="${WORKER_CPUS:-3}"
LOCK="${WORKER_LOCK:-/tmp/seekingbeta-worker.lock}"
LOCK_WAIT="${WORKER_LOCK_WAIT_SEC:-10800}"   # 3 h: covers the longest job ceiling
NETWORK="${WORKER_NETWORK:-pythia-network}"  # docker-compose.yml networks.default.name
BUILD_LOG="${WORKER_BUILD_LOG:-$REPO/logs/worker_build.log}"
BUILD_TIMEOUT="${WORKER_BUILD_TIMEOUT_SEC:-3600}"   # cold build: base image + torch/tensorflow wheels
CMD_TIMEOUT="${WORKER_CMD_TIMEOUT_SEC:-3600}"
# A container still running when we get the lock lost its shell (kill -9, dropped
# SSH), so nothing enforces its ceiling any more. Let a job container run to the
# longest job ceiling (options 10800 s + kill grace), a --cmd container to its own
# ceiling, then stop it.
ORPHAN_MAX="${WORKER_ORPHAN_MAX_SEC:-10860}"
# What the image does NOT contain (.dockerignore, Dockerfile rm); edits there must
# not mark the tag dirty. A train job rewrites tracked files under artifacts/, and
# .env files are never COPYed (**/.env, **/.env.*).
NOT_IN_IMAGE=(':(exclude)pythia_divination/artifacts' ':(exclude)pythia_divination/data/sports'
              ':(exclude)pythia_divination/data/universe.csv' ':(exclude)pythia_divination/logs'
              ':(exclude,glob)pythia_divination/**/.env' ':(exclude,glob)pythia_divination/**/.env.*'
              ':(exclude,glob)pythia_divination/**/build/**' ':(exclude,glob)pythia_divination/**/dist/**'
              ':(exclude,glob)runpod/sports/*.md')

# Logging must never abort the script: a trap that dies on a write to a hung-up
# terminal would skip the docker stop after it.
log() { echo "[worker-local] $(date -u +%FT%TZ) $*" >&2 || true; }
fail_json() { python3 -c 'import json,sys; print(json.dumps({"ok": False, "error": sys.argv[1]}))' "$1"; }

image_tag() {
  local tag
  tag="$(git rev-parse --short=10 HEAD:pythia_divination)-$(git rev-parse --short=10 HEAD:runpod/sports)-$(git rev-parse --short=6 HEAD:.dockerignore)"
  # Tracked edits, staged files and new untracked files that would be COPYed:
  # always rebuild (the layer cache keeps it quick). --no-optional-locks: a
  # read-only check must not take .git/index.lock while a deploy pulls.
  if [ -n "$(git --no-optional-locks status --porcelain --untracked-files=all -- pythia_divination runpod/sports .dockerignore "${NOT_IN_IMAGE[@]}" | head -n 1)" ]; then
    tag="$tag-dirty"
  fi
  echo "$tag"
}

# Call with the lock held: a build while a job runs would stack an uncapped
# docker build on top of a 10g container, and the prune must not remove a tag
# that a waiting invocation already resolved.
ensure_image() {
  TAG="$(image_tag)"
  if [[ "$TAG" != *-dirty ]] && docker image inspect "$IMAGE:$TAG" >/dev/null 2>&1; then
    return 0
  fi
  log "building $IMAGE:$TAG (runpod/sports/Dockerfile, context = repo root; log: $BUILD_LOG)"
  mkdir -p "$(dirname "$BUILD_LOG")"
  # --force-rm: the legacy builder keeps a failed step's container otherwise.
  # --foreground keeps the CLI in the terminal's process group, so Ctrl-C cancels it.
  if ! timeout --foreground --kill-after=60 "$BUILD_TIMEOUT" \
       docker build --force-rm -f runpod/sports/Dockerfile -t "$IMAGE:$TAG" . > "$BUILD_LOG" 2>&1; then
    tail -n 30 "$BUILD_LOG" >&2 || true
    log "image build FAILED (or passed its ${BUILD_TIMEOUT}s ceiling)"
    return 1
  fi
  ( set +e; remove_old_images ) >/dev/null 2>&1 || true
  log "built $IMAGE:$TAG; images on disk: $(docker system df --format '{{.Size}} ({{.Reclaimable}} reclaimable)' 2>/dev/null | head -n 1)"
}

# An image and its ancestors (one record per classic-builder step), newest first.
image_chain() {
  local id="$1" n=0
  while [ -n "$id" ] && [ "$n" -lt 64 ] && docker image inspect "$id" >/dev/null 2>&1; do
    echo "$id"
    id="$(docker image inspect -f '{{.Parent}}' "$id" 2>/dev/null)"
    n=$((n + 1))
  done
}

# Remove older tags, and the untagged image a -dirty rebuild leaves behind (the
# Dockerfile's LABEL scopes that to worker images), each with the step records
# only it uses. Plain `docker rmi` (default prune) also deleted the step records
# the CURRENT image was built from under the containerd image store, so the next
# build reinstalled torch/tensorflow (~25 min); `--no-prune` alone would keep
# every replaced chain (a multi-GB pip layer per requirements change). So walk
# each old image's parents and delete them --no-prune down to the first record
# the current image still uses.
remove_old_images() {
  local keep ref top chain id n
  keep="$(image_chain "$(docker image inspect -f '{{.Id}}' "$IMAGE:$TAG")")"
  # Only with the whole current chain in hand (it ends at the tagged base image):
  # a chain cut short by a daemon hiccup would let the walk delete our own cache.
  n="$(docker image inspect -f '{{len .RepoTags}}' "$(printf '%s\n' "$keep" | tail -n 1)" 2>/dev/null)"
  [ -n "$n" ] && [ "$n" -gt 0 ] || return 0
  { docker image ls "$IMAGE" --format '{{.Repository}}:{{.Tag}}' | grep -vx "$IMAGE:$TAG"
    docker image ls -q --no-trunc --filter dangling=true --filter "label=seekingbeta.worker=1"
  } | while read -r ref; do
    [ -n "$ref" ] || continue
    top="$(docker image inspect -f '{{.Id}}' "$ref")" || continue
    printf '%s\n' "$keep" | grep -qxF "$top" && continue    # part of the current image
    chain="$(image_chain "$top")"
    docker rmi --no-prune "$ref" || continue                 # in use: keep it whole
    docker image inspect "$top" >/dev/null 2>&1 && continue  # still tagged elsewhere
    for id in $(printf '%s\n' "$chain" | tail -n +2); do
      printf '%s\n' "$keep" | grep -qxF "$id" && break
      [ "$(docker image inspect -f '{{len .RepoTags}}' "$id")" = "0" ] || break
      docker rmi --no-prune "$id" || break
    done
  done
}

acquire_lock() {
  exec 9>"$LOCK"
  if ! flock -w "$LOCK_WAIT" 9; then
    log "another worker job still holds $LOCK after ${LOCK_WAIT}s"
    return 1
  fi
  # Until a container runs, a signal just ends the script (and an orphan wait).
  WPID=""
  trap '[ -z "$WPID" ] || kill "$WPID" 2>/dev/null || true; log "interrupted"; exit 130' INT TERM HUP
}

# Trap action while a container runs: stop it, or, if it is not running yet, make
# the starting `timeout docker run` give up and remove what it created.
stop_run() {  # <container name> <pid of the background timeout>
  if running "$1"; then
    docker stop -t 20 "$1" >/dev/null 2>&1 || true
  else
    [ -z "$2" ] || kill -TERM "$2" 2>/dev/null || true
    sleep 2 || true; stop_if_running "$1" 20
    docker rm -f "$1" >/dev/null 2>&1 || true
  fi
  log "signal: stopped $1"
}

running() { [ "$(docker container inspect -f '{{.State.Running}}' "$1" 2>/dev/null || true)" = "true" ]; }
stop_if_running() { if running "$1"; then docker stop -t "${2:-10}" "$1" >/dev/null 2>&1 || true; fi; }

# Call with the lock held, before anything else (a build next to an orphaned 10g
# container is what the lock exists to prevent). Any container still running under
# one of our names lost its shell, so no ceiling applies to it. Wait until it
# reaches its ceiling in age, stop it if needed, then wait for its --rm removal
# (asynchronous after it stops) so the fixed name is free again.
clear_containers() {
  local name limit started age left i
  for name in "$NAME" "$NAME-cmd"; do
    limit="$ORPHAN_MAX"; [ "$name" = "$NAME-cmd" ] && limit=$(( CMD_TIMEOUT + 60 ))
    if running "$name"; then
      started="$(docker container inspect -f '{{.State.StartedAt}}' "$name" 2>/dev/null || true)"
      age=$(( $(date +%s) - $(date -d "$started" +%s 2>/dev/null || date +%s) ))
      left=$(( limit - age ))
      if [ "$left" -gt 0 ]; then
        log "container $name is still running without its shell (age ${age}s); waiting up to ${left}s"
        # In the background so a signal reaches the early trap (which kills it).
        timeout "$left" docker wait "$name" >/dev/null 2>&1 & WPID=$!
        wait "$WPID" || true; WPID=""
      fi
      if running "$name"; then
        log "stopping orphaned container $name (age >= ${limit}s)"
        docker stop -t 20 "$name" >/dev/null 2>&1 || true
      fi
    fi
    docker rm -f "$name" >/dev/null 2>&1 || true
    for i in $(seq 1 30); do
      docker container inspect "$name" >/dev/null 2>&1 || continue 2
      sleep 1
    done
    log "container name $name still taken after 30s"
    return 1
  done
  return 0
}

# Values come from the exported environment (.env above), so no secret ever sits on
# a docker command line where `ps` would show it.
export AWS_REGION="${AWS_REGION:-us-west-2}" AWS_DEFAULT_REGION="${AWS_REGION:-us-west-2}"
export S3_BUCKET="${S3_BUCKET:-seekingbeta-ml-artifacts-555336569511}"
ENV_ARGS=(-e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY -e AWS_REGION -e AWS_DEFAULT_REGION -e S3_BUCKET)
# Extra worker knobs to pass through (space-separated names, e.g. "SPORTS_EXPORT_TIMEOUT_SEC MLB_UPCOMING_BOARD_DAYS").
for v in ${WORKER_PASS_ENV:-}; do ENV_ARGS+=(-e "$v"); done

case "${1:-}" in
  --build)
    acquire_lock || exit 3
    clear_containers || exit 3
    ensure_image
    exit 0;;
  --cmd)
    shift
    [ "$#" -gt 0 ] || { log "--cmd needs a command"; exit 2; }
    # Under the lock too: the options ingest runs right after the options job, the
    # moment the waiting stock sweep would otherwise start its 10g container.
    acquire_lock || exit 3
    clear_containers || exit 3
    ensure_image
    CNAME="$NAME-cmd"
    export DATABASE_URL="${WORKER_DATABASE_URL:-postgresql://${POSTGRES_USER:-postgres}:${POSTGRES_PASSWORD:-pythia_secret}@postgres:5432/${POSTGRES_DB:-pythia}}"
    # Background + wait, like a job: Ctrl-C, a cron kill or a dropped SSH reaches
    # the trap, which stops the container. fd 9 (the lock) stays open in timeout +
    # docker run, and in this script until the stop below.
    CPID=""
    trap 'stop_run "$CNAME" "$CPID"; exit 143' INT TERM HUP
    START=$(date +%s)
    timeout --signal=TERM --kill-after=60 "$CMD_TIMEOUT" \
      docker run --rm --init --name "$CNAME" --network "$NETWORK" --memory 4g --memory-swap 4g --cpus "$CPUS" \
      "${ENV_ARGS[@]}" -e DATABASE_URL -w /work/pythia_divination "$IMAGE:$TAG" "$@" &
    CPID=$!
    RC=0; wait "$CPID" || RC=$?
    ELAPSED=$(( $(date +%s) - START ))
    # The CLI can exit while the container runs on (kill-after path, a write error
    # on the log): stop it while we still hold the lock.
    stop_if_running "$CNAME"
    if [ "$RC" -eq 124 ] || { [ "$RC" -eq 137 ] && [ "$ELAPSED" -ge "$CMD_TIMEOUT" ]; }; then
      log "--cmd hit its ${CMD_TIMEOUT}s ceiling (rc=$RC)"
    elif [ "$RC" -eq 137 ]; then
      log "--cmd was OOM-killed at the 4g memory cap (rc=137)"
    elif [ "$RC" -ne 0 ]; then
      log "--cmd exited rc=$RC"
    fi
    exit "$RC";;
  "")
    log "usage: ops/run_worker_local.sh '<job json>' | --cmd <command...> | --build"
    exit 2;;
esac

BODY="$1"
JTYPE="$(printf '%s' "$BODY" | python3 -c 'import json,sys; d=json.load(sys.stdin); print((d.get("input", d) or {}).get("type", "sports_export"))' 2>/dev/null || echo '?')"
case "$JTYPE" in
  health)            DEFAULT_TIMEOUT=600;;
  stock_predictions) DEFAULT_TIMEOUT=2700;;    # sweep deadline 1500s + handler backstop 1700s + syncs
  options_archive)   DEFAULT_TIMEOUT=10800;;   # full universe, throttled: ~1.5-2 h (the curated ~170 take minutes)
  train)             DEFAULT_TIMEOUT=7200;;    # TRAIN_TIMEOUT_SEC 3600 + data fetch + syncs
  *)                 DEFAULT_TIMEOUT=7200;;    # sports_export: up to 7 sports in sequence
esac
JOB_TIMEOUT="${WORKER_TIMEOUT_SEC:-$DEFAULT_TIMEOUT}"

if ! acquire_lock; then
  fail_json "worker busy: lock held for ${LOCK_WAIT}s"
  exit 3
fi
if ! clear_containers; then
  fail_json "worker busy: container name $NAME still taken"
  exit 3
fi
ensure_image || { fail_json "worker image build failed (see $BUILD_LOG)"; exit 1; }

OUT="$(mktemp)"
cleanup() { rm -f "$OUT"; }
CPID=""
trap cleanup EXIT
trap 'stop_run "$NAME" "$CPID"; cleanup; exit 143' INT TERM HUP

log "job type=$JTYPE image=$IMAGE:$TAG memory=$MEM cpus=$CPUS timeout=${JOB_TIMEOUT}s"
START=$(date +%s)
# Background + wait, so a TERM to this script (cron timeout, killed SSH) reaches the
# trap and stops the container instead of orphaning it. `timeout` TERMs docker run
# at the ceiling; docker proxies that to the job (sig-proxy, non-TTY), and the
# explicit stop below catches a job that ignores it. --init matters: without it
# python is PID 1, which ignores TERM, so the job ran on until the SIGKILL.
timeout --signal=TERM --kill-after=60 "$JOB_TIMEOUT" docker run --rm --init --name "$NAME" \
  --memory "$MEM" --memory-swap "$MEM" --cpus "$CPUS" --shm-size 1g \
  "${ENV_ARGS[@]}" \
  -v seekingbeta_worker_sports_data:/work/pythia_divination/data/sports \
  -v seekingbeta_worker_artifacts:/work/pythia_divination/artifacts \
  "$IMAGE:$TAG" python -u /work/run_local.py "$BODY" > "$OUT" &
CPID=$!
RC=0; wait "$CPID" || RC=$?
ELAPSED=$(( $(date +%s) - START ))
TIMED_OUT=0
if [ "$RC" -eq 124 ] || { [ "$RC" -eq 137 ] && [ "$ELAPSED" -ge "$JOB_TIMEOUT" ]; }; then
  TIMED_OUT=1; RC=124
fi
# Whatever the rc: the CLI can exit while the container runs on (kill-after path,
# a write error), and nothing would stop it once the lock is released.
stop_if_running "$NAME"
log "job type=$JTYPE finished rc=$RC in ${ELAPSED}s"

RESULT="$(tail -n 1 "$OUT")"
if [ "$TIMED_OUT" -eq 1 ]; then
  RESULT="$(fail_json "worker hit its ${JOB_TIMEOUT}s ceiling and was stopped")"
elif [ -z "$RESULT" ]; then
  if [ "$RC" -eq 137 ]; then
    RESULT="$(fail_json "worker OOM-killed at the ${MEM} memory cap")"
  else
    RESULT="$(fail_json "worker exited rc=$RC without a result")"
  fi
fi
printf '%s\n' "$RESULT"
exit "$RC"
