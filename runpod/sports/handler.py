"""RunPod serverless worker — Pythia sports-board exports.

Offloads the heavy per-sport board exports (the jobs that OOM'd the 7.6 GB EC2
box on 2026-06-19/20) to RunPod. The worker:

  1. syncs inputs from S3 — the normalized sport data + model artifacts that are
     gitignored on EC2 (so they live in S3, not in the image),
  2. runs the SAME export scripts the EC2 cron runs (pythia_divination/scripts/
     export_*_frontend_data.py), unmodified, from the same /work/pythia_divination
     working dir so all the relative-path resolution matches the box,
  3. pushes the resulting board JSON back to S3 (frontend-boards/ prefix).

The EC2 side (ops/refresh_sports_runpod.sh) then triggers this worker, waits,
`aws s3 sync`s the boards down, and rebuilds prophecy. Net effect: the multi-GB
export memory runs on RunPod, never on the box.

Job contract (RunPod `input`):
  {"input": {"type": "sports_export", "sport": "mlb"}}                  # one sport
  {"input": {"type": "sports_export", "sports": ["mlb", "golf"]}}       # several
  {"input": {"type": "sports_export", "sports": ["all"]}}               # every sport
  {"input": {"type": "stock_predictions", "universe": "core",
             "tickers": ["AAPL", ...], "models": ["lstm_5d", ...]}}     # daily LSTM sweep
  {"input": {"type": "health"}}                                         # readiness

Returns: {"ok": bool, "results": [{"sport","ok","exit_code","boards":[...],"log_tail"}]}

stock_predictions runs pythia_divination/scripts/export_stock_predictions.py (the
torch options LSTMs over the curated universe + the extra tickers the box passes:
homepage, tier lists, user watchlists) and uploads stock_predictions_latest.json
to the same frontend-boards/ prefix. It is what replaced the always-on divination
container on the web box (2026-09-19): prophecy serves this file for /predict/*.

Layout in the image (see Dockerfile): code at /work/pythia_divination, output dir
/work/pythia_prophecy/frontend/src/data (so the export scripts' PROJ_ROOT =
parents[2] resolves to /work, matching the EC2 repo layout). data/ + artifacts/
are emptied at build time and re-synced from S3 here at runtime.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import time
from pathlib import Path

import runpod

# Bump on every worker-affecting change: the RunPod GitHub build is invisible from
# the box, so ops polls {"type":"health"} until "build" reports the expected tag
# before trusting a re-export to carry new code.
HANDLER_BUILD = "2026-12-03.3"

REPO = Path(os.getenv("PYTHIA_REPO", "/work"))
DIV = REPO / "pythia_divination"
OUTPUT_DIR = REPO / "pythia_prophecy" / "frontend" / "src" / "data"

S3_BUCKET = os.getenv("S3_BUCKET", "seekingbeta-ml-artifacts-555336569511")
AWS_REGION = os.getenv("AWS_REGION", "us-west-2")
SPORTS_DATA_PREFIX = os.getenv("SPORTS_DATA_S3_PREFIX", "sports-data").strip("/")
ARTIFACTS_S3_URI = os.getenv("ARTIFACTS_S3_URI", f"s3://{S3_BUCKET}/artifacts/artifacts/")
BOARDS_PREFIX = os.getenv("BOARDS_S3_PREFIX", "frontend-boards").strip("/")
RUN_TIMEOUT_SEC = int(os.getenv("SPORTS_EXPORT_TIMEOUT_SEC", "1800"))
SYNC_TIMEOUT_SEC = int(os.getenv("S3_SYNC_TIMEOUT_SEC", "1800"))
TRAIN_TIMEOUT_SEC = int(os.getenv("TRAIN_TIMEOUT_SEC", "3600"))
# The sweep script stops submitting tickers at its own --deadline-seconds and still
# writes a valid partial file; this outer timeout is the hard backstop and must stay
# below the endpoint's execution timeout (README: >= 1800s) so the upload step runs.
STOCK_PREDICTIONS_TIMEOUT_SEC = int(os.getenv("STOCK_PREDICTIONS_TIMEOUT_SEC", "1700"))
STOCK_PREDICTIONS_DEADLINE_SEC = int(os.getenv("STOCK_PREDICTIONS_DEADLINE_SEC", "1500"))

# Per-sport: which data/sports/<dir> subtree(s) to sync from S3, and the command
# chain to run (cwd = DIV). Mirrors ops/refresh_sports_cron.sh exactly — tennis
# needs an ingest + build step before its export; the rest are export-only.
SPORTS = {
    "mlb":        {"data": ["mlb"],        "cmds": [["python", "-u", "scripts/export_mlb_frontend_data.py"]]},
    "soccer":     {"data": ["soccer"],     "cmds": [["python", "-u", "scripts/export_soccer_frontend_data.py"]]},
    "golf":       {"data": ["pga"],        "cmds": [["python", "-u", "scripts/export_frontend_data.py"]]},
    "basketball": {"data": ["basketball"], "cmds": [["python", "-u", "scripts/export_basketball_frontend_data.py"]]},
    # Football: refresh the nflverse tables through the CURRENT season first (the
    # schedule carries every remaining 2026 game, results land weekly), otherwise the
    # export only knows the seasons seeded in June and "upcoming" stays empty all year.
    # The export reads DERIVED tables (football_team_game_logs / qb_week_logs /
    # roster_week_summaries _latest) that only build_training_dataset writes, so the
    # chain is ingest -> build -> export like tennis; without the build step every
    # 2026 board shipped with "Record pending" and all-zero QB radars (2026-09-20).
    "football":   {"data": ["football"],   "cmds": [
        ["python", "-u", "-m", "sports.football.ingest_history", "--season-start", "2020", "--season-end", str(dt.datetime.utcnow().year)],
        ["python", "-u", "-m", "sports.football.build_training_dataset", "--season-start", "2020", "--season-end", str(dt.datetime.utcnow().year)],
        ["python", "-u", "scripts/export_football_frontend_data.py"],
    ]},
    "olympics":   {"data": ["olympics"],   "cmds": [["python", "-u", "scripts/export_olympics_frontend_data.py"]]},
    "tennis":     {"data": ["wta"],        "cmds": [
        ["python", "-m", "sports.wta.ingest", "--start-year", "2020", "--end-year", str(dt.datetime.utcnow().year), "--force"],
        ["python", "-m", "sports.wta.build_training_dataset"],
        ["python", "-u", "scripts/export_wta_frontend_data.py"],
    ]},
}


def _run(cmd, cwd, timeout, env=None):
    print(f"[worker] $ {' '.join(cmd)}  (cwd={cwd})", flush=True)
    try:
        p = subprocess.run(
            cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=timeout, check=False, env=env,
        )
    except subprocess.TimeoutExpired as exc:
        out = (exc.output or "") if isinstance(exc.output, str) else ""
        print(f"[worker] TIMEOUT after {timeout}s", flush=True)
        return 124, out + f"\n[worker] TIMEOUT after {timeout}s"
    out = p.stdout or ""
    print(out[-4000:], flush=True)
    return p.returncode, out


def _aws_sync(src, dest, timeout=SYNC_TIMEOUT_SEC):
    Path(dest).mkdir(parents=True, exist_ok=True)
    # --exact-timestamps: aws s3 sync (S3->local) ignores same-sized files by default,
    # so an updated model/data file of the same byte size would be silently skipped.
    return _run(["aws", "s3", "sync", src, dest, "--region", AWS_REGION,
                 "--exact-timestamps", "--only-show-errors"], REPO, timeout)


def _sync_artifacts():
    # Sync EVERY job (no cross-job cache). A warm/reused RunPod worker would otherwise
    # keep serving the artifacts it pulled on its FIRST job, so an updated model (e.g. a
    # retrain) would never reach it. aws s3 sync is incremental, so on a warm worker this
    # only pulls the changed files.
    rc, _ = _aws_sync(ARTIFACTS_S3_URI, str(DIV / "artifacts") + "/")
    if rc != 0:
        raise RuntimeError(f"artifact sync failed (rc={rc}) from {ARTIFACTS_S3_URI}")


def _sync_sport_data(sport):
    for sub in SPORTS[sport]["data"]:
        src = f"s3://{S3_BUCKET}/{SPORTS_DATA_PREFIX}/{sub}/"
        rc, _ = _aws_sync(src, str(DIV / "data" / "sports" / sub) + "/")
        if rc != 0:
            raise RuntimeError(f"data sync failed for '{sub}' (rc={rc}) from {src}")


def _is_empty_json_list(path):
    try:
        return json.loads(path.read_text(encoding="utf-8")) == []
    except Exception:  # noqa: BLE001
        return False


def _upload_boards(since_ts, failed=False):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    uploaded = []
    for f in sorted(OUTPUT_DIR.glob("*.json")):
        # Only files this export run actually (re)wrote — robust to naming.
        if f.stat().st_mtime >= since_ts - 1:
            if failed and _is_empty_json_list(f):
                # A failed run that wrote "no boards" must not replace yesterday's file.
                print(f"[worker] skip empty {f.name} from a failed run", flush=True)
                continue
            rc, _ = _run(
                ["aws", "s3", "cp", str(f), f"s3://{S3_BUCKET}/{BOARDS_PREFIX}/{f.name}",
                 "--region", AWS_REGION, "--only-show-errors"],
                REPO, 900,
            )
            if rc != 0:
                raise RuntimeError(f"board upload failed for {f.name} (rc={rc})")
            uploaded.append(f.name)
    return uploaded


# Sports whose exporters publish betting markets and log every published pick
# (pythia_divination/sports/market_log.py). The log lives in S3 under
# sports-data/market_picks/<sport>/ -- a prefix the worker's IAM user can already
# read and write -- one write-once file per bake. Pulled before the export so
# grading sees all earlier snapshots; new files pushed after. Never `sync --delete`:
# the log is append-only by design (it is what market records are graded from).
MARKET_LOG_SPORTS = {"mlb", "football", "basketball", "soccer"}
MARKET_PICKS_DIR = DIV / "data" / "sports" / "market_picks"

# Published files an exporter reads back so that, when an input is incomplete (a
# failed football-data season, a missing basketball season table), it keeps the
# previous record for that league instead of rewriting it from partial data. The
# image's output dir starts empty, so seed them from frontend-boards/ first. They
# are back-dated so they are only re-uploaded if the export rewrites them.
PREVIOUS_BOARD_FILES = {
    "soccer": ["soccer_historical_backtests.json", "soccer_track_record.json"],
    "basketball": ["basketball_historical_backtests.json", "basketball_model_record.json"],
}
# Input caches worth keeping between cold workers (finished football-data seasons
# never change; re-downloading ~30 CSVs a run is where partial failures came from).
# Basketball: the export appends boxscores of newly finished games to its normalized
# tables; without the upload every cold worker refetches the whole season from the
# CDN, and once that outgrows the refresh budget the season guard withholds the NBA.
PERSIST_INPUT_DIRS = {"soccer": ["soccer/raw"], "basketball": ["basketball/normalized"]}


def _seed_previous_boards(sport):
    seeded = []
    old = time.time() - 600
    for name in PREVIOUS_BOARD_FILES.get(sport, []):
        dest = OUTPUT_DIR / name
        rc, _ = _run(["aws", "s3", "cp", f"s3://{S3_BUCKET}/{BOARDS_PREFIX}/{name}", str(dest),
                      "--region", AWS_REGION, "--only-show-errors"], REPO, 300)
        if rc == 0 and dest.exists():
            os.utime(dest, (old, old))
            seeded.append(name)
        else:
            print(f"[worker] no previous {name} to seed (rc={rc})", flush=True)
    return seeded


def _persist_inputs(sport):
    for sub in PERSIST_INPUT_DIRS.get(sport, []):
        local = DIV / "data" / "sports" / sub
        if not local.exists():
            continue
        # upload only, never --delete: the cache only grows
        _run(["aws", "s3", "sync", str(local) + "/", f"s3://{S3_BUCKET}/{SPORTS_DATA_PREFIX}/{sub}/",
              "--region", AWS_REGION, "--only-show-errors"], REPO, SYNC_TIMEOUT_SEC)


def _sync_market_picks_down(sport):
    src = f"s3://{S3_BUCKET}/{SPORTS_DATA_PREFIX}/market_picks/{sport}/"
    rc, _ = _aws_sync(src, str(MARKET_PICKS_DIR / sport) + "/")
    if rc != 0:
        raise RuntimeError(f"market pick log sync failed for {sport} (rc={rc}) from {src}")


def _upload_market_picks(sport, since_ts):
    directory = MARKET_PICKS_DIR / sport
    uploaded = []
    for f in sorted(directory.glob("picks_*.jsonl")) if directory.exists() else []:
        if f.stat().st_mtime < since_ts - 1:
            continue  # existing snapshot pulled from S3: never re-upload or overwrite
        dest = f"s3://{S3_BUCKET}/{SPORTS_DATA_PREFIX}/market_picks/{sport}/{f.name}"
        rc, _ = _run(["aws", "s3", "cp", str(f), dest, "--region", AWS_REGION, "--only-show-errors"], REPO, 300)
        if rc != 0:
            raise RuntimeError(f"market pick upload failed for {f.name} (rc={rc})")
        uploaded.append(f.name)
    return uploaded


def _export_one(sport):
    if sport not in SPORTS:
        return {"sport": sport, "ok": False, "error": f"unknown sport '{sport}'", "known": sorted(SPORTS)}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        _sync_artifacts()
        _sync_sport_data(sport)
        if sport in MARKET_LOG_SPORTS:
            _sync_market_picks_down(sport)
    except Exception as exc:  # noqa: BLE001
        return {"sport": sport, "ok": False, "error": f"input sync failed: {exc}"}
    seeded = _seed_previous_boards(sport)

    start = time.time()
    last_rc, last_log = 0, ""
    for cmd in SPORTS[sport]["cmds"]:
        last_rc, last_log = _run(cmd, DIV, RUN_TIMEOUT_SEC)
        if last_rc != 0:
            break  # stop the chain, but still upload any boards already written

    # Upload whatever boards this run produced, even on partial failure. Each board is
    # written atomically at the end of its phase, so e.g. if the MLB *upcoming* phase
    # OOMs (exit -9), the *historical* board from phase 1 is already complete on disk —
    # publish it rather than losing the whole run.
    try:
        boards = _upload_boards(start, failed=last_rc != 0)
    except Exception as exc:  # noqa: BLE001
        return {"sport": sport, "ok": False, "exit_code": last_rc, "boards": [], "error": f"board upload failed: {exc}", "log_tail": last_log[-1500:]}
    picks = []
    if sport in MARKET_LOG_SPORTS:
        try:
            picks = _upload_market_picks(sport, start)
        except Exception as exc:  # noqa: BLE001
            # Boards are already published; a failed log upload must be loud (the
            # next run would grade without this snapshot) but not unpublish them.
            return {"sport": sport, "ok": False, "exit_code": last_rc, "boards": boards,
                    "error": f"market pick log upload failed: {exc}", "log_tail": last_log[-1500:]}
    if last_rc == 0:
        _persist_inputs(sport)
    return {"sport": sport, "ok": last_rc == 0, "exit_code": last_rc, "boards": boards,
            "market_pick_snapshots": picks, "seeded_previous": seeded, "log_tail": last_log[-1500:]}


def _options_universe():
    """Default options-archive universe WITHOUT importing config.settings (that
    triggers Settings.load() which REQUIRES DATABASE_URL — absent in the worker).
    Reads pythia_divination/config.yaml's curated list via universe.load_universe.
    data/universe.csv is excluded from the image, so this resolves to the ~170
    curated set; sync that csv into the worker for the full ~6700 long tail."""
    import sys as _sys
    if str(DIV) not in _sys.path:
        _sys.path.insert(0, str(DIV))
    fallback = ["AAPL", "MSFT", "GOOGL", "AMZN", "META"]
    try:
        import yaml
        from universe import load_universe
        cfg = yaml.safe_load((DIV / "config.yaml").read_text()) or {}
        base = cfg.get("universe") or fallback
        return sorted({str(t).upper() for t in load_universe(base_universe=base)})
    except Exception as exc:  # noqa: BLE001
        print(f"[options-archive] universe load failed ({exc}); using fallback", flush=True)
        return sorted(fallback)


def _options_archive(payload):
    """Snapshot the daily options features for the universe and write the day's
    parquet to S3 (the EC2 side ingests it into Postgres — this worker has no DB).

    Mirrors models/quant/options_archive.run_daily_archive, minus the Postgres
    write: snapshot_symbol per ticker -> rows -> DataFrame -> S3 parquet at the
    SAME key the box's export uses (options_archive/dt=<date>/...). Default source
    is yfinance (no Schwab token in the worker; set source/QUANT_OPTIONS_SOURCE +
    sync a token for real greeks)."""
    import sys as _sys
    if str(DIV) not in _sys.path:
        _sys.path.insert(0, str(DIV))
    import datetime as _dt
    import tempfile
    import time as _time

    import pandas as pd
    from models.quant.options_archive import ARCHIVE_SLEEP_SECONDS, snapshot_symbol
    from models.quant.options_features import FEATURE_COLUMNS

    tickers = payload.get("tickers")
    if isinstance(tickers, str):
        tickers = [t.strip().upper() for t in tickers.split(",") if t.strip()]
    if not tickers:
        env = os.getenv("OPTIONS_ARCHIVE_TICKERS", "").strip()
        tickers = ([t.strip().upper() for t in env.split(",") if t.strip()] if env
                   else _options_universe())
    source = str(payload.get("source") or os.getenv("QUANT_OPTIONS_SOURCE", "yfinance")).strip() or "yfinance"
    trade_date = _dt.datetime.utcnow().strftime("%Y-%m-%d")
    print(f"[options-archive] {len(tickers)} tickers, source={source}, date={trade_date}", flush=True)

    rows, by_source, failed = [], {}, 0
    for i, sym in enumerate(tickers):
        try:
            snap = snapshot_symbol(sym, source=source)
        except Exception as exc:  # noqa: BLE001
            print(f"[options-archive] {sym} error: {exc}", flush=True)
            snap = None
        if not snap:
            failed += 1
        else:
            row = {"symbol": sym.upper(), "trade_date": trade_date, "source": snap["source"],
                   "options_live": bool(snap["options_live"]), "underlying_price": snap["underlying_price"]}
            for c in FEATURE_COLUMNS:
                row[c] = snap["features"].get(c)
            rows.append(row)
            by_source[snap["source"]] = by_source.get(snap["source"], 0) + 1
        if ARCHIVE_SLEEP_SECONDS and i + 1 < len(tickers):
            _time.sleep(ARCHIVE_SLEEP_SECONDS)
        if len(tickers) > 200 and (i + 1) % 250 == 0:
            print(f"[options-archive] progress {i+1}/{len(tickers)} stored={len(rows)} failed={failed}", flush=True)

    if not rows:
        return {"ok": False, "trade_date": trade_date, "requested": len(tickers), "stored": 0,
                "failed": failed, "error": "no rows snapshotted"}

    df = pd.DataFrame(rows, columns=["symbol", "trade_date", "source", "options_live",
                                     "underlying_price", *FEATURE_COLUMNS])
    prefix = os.getenv("OPTIONS_ARCHIVE_S3_PREFIX", "options_archive").strip("/")
    s3_uri = f"s3://{S3_BUCKET}/{prefix}/dt={trade_date}/options_features_{trade_date}.parquet"
    with tempfile.TemporaryDirectory() as tmp:
        local = f"{tmp}/options_features_{trade_date}.parquet"
        df.to_parquet(local, index=False)
        rc, _ = _run(["aws", "s3", "cp", local, s3_uri, "--region", AWS_REGION, "--only-show-errors"], REPO, 600)
        if rc != 0:
            return {"ok": False, "trade_date": trade_date, "stored": len(rows), "failed": failed,
                    "error": f"s3 upload rc={rc}"}
    return {"ok": True, "trade_date": trade_date, "requested": len(tickers), "stored": len(rows),
            "failed": failed, "by_source": by_source, "s3_uri": s3_uri}


def _train(payload):
    """Run models.train on the worker, then upload the trained artifacts to S3.

    models.train imports config.settings, whose Settings.load() REQUIRES DATABASE_URL
    — the worker has none, so set a dummy (training never connects; STORE_TRAINING
    stays off) and default to Yahoo data (no Alpaca creds on the worker). Artifacts
    land in DIV/artifacts/<model>/<task>/ then sync to s3://.../artifacts/artifacts/ —
    the prefix the box auto-pulls via AUTO_DOWNLOAD_ARTIFACTS on the next divination start."""
    # Pull the current artifacts first. A warm RunPod worker, and the persistent
    # artifacts volume of the local runner (ops/run_worker_local.sh), may hold copies
    # older than S3. This pull also gives every S3-backed file an mtime before
    # `started`, so the files this run writes are exactly the fresh ones uploaded.
    try:
        _sync_artifacts()
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "exit_code": 0, "error": f"artifact sync failed: {exc}"}
    started = time.time()

    env = dict(os.environ)
    env.setdefault("DATABASE_URL", "postgresql://unused:unused@127.0.0.1:5432/none")
    env["STORE_TRAINING"] = "0"
    env.setdefault("DATA_SOURCE", "yahoo")

    cmd = ["python", "-m", "models.train"]
    model, task = payload.get("model"), payload.get("task")
    if payload.get("all") or not (model or task):
        cmd.append("--all")
    else:
        if model:
            cmd += ["--model", str(model)]
        if task:
            cmd += ["--task", str(task)]
    tickers = payload.get("tickers")
    if tickers:
        if isinstance(tickers, str):
            tickers = [t.strip() for t in tickers.split(",") if t.strip()]
        cmd += ["--tickers", *[str(t).upper() for t in tickers]]

    rc, log = _run(cmd, DIV, TRAIN_TIMEOUT_SEC, env=env)
    if rc != 0:
        return {"ok": False, "exit_code": rc, "cmd": " ".join(cmd), "log_tail": log[-2500:]}

    art = DIV / "artifacts"
    # The directory always holds the synced artifacts now, so "produced" means files
    # written by this run.
    fresh = [p for p in art.rglob("*") if p.is_file() and p.stat().st_mtime >= started] if art.exists() else []
    if not fresh:
        return {"ok": False, "exit_code": 0, "error": "no artifacts produced", "log_tail": log[-2000:]}
    # Upload exactly the files this run wrote. A whole-directory sync would also
    # republish leftovers in the persistent volume, including keys deleted from S3.
    includes = []
    for p in fresh:
        includes += ["--include", p.relative_to(art).as_posix()]
    rc2, _ = _run(["aws", "s3", "sync", str(art) + "/", ARTIFACTS_S3_URI, "--exclude", "*", *includes,
                   "--region", AWS_REGION, "--only-show-errors"], REPO, SYNC_TIMEOUT_SEC)
    if rc2 != 0:
        return {"ok": False, "exit_code": 0, "error": f"artifact upload rc={rc2}", "log_tail": log[-1500:]}
    trained = sorted({p.relative_to(art).parts[0] for p in fresh if len(p.relative_to(art).parts) > 1})
    return {"ok": True, "exit_code": 0, "cmd": " ".join(cmd), "trained_models": trained,
            "artifacts_uri": ARTIFACTS_S3_URI, "log_tail": log[-1500:]}


def _stock_predictions(payload):
    """Daily torch-LSTM sweep -> frontend-boards/stock_predictions_latest.json.

    Runs scripts/export_stock_predictions.py with the artifacts freshly synced from
    S3 (artifacts/artifacts/<model>/torch/). Like _train: dummy DATABASE_URL so
    config.settings imports, Yahoo data (no Alpaca creds here; add ALPACA_KEY_ID/
    ALPACA_SECRET_KEY + DATA_SOURCE=alpaca to the endpoint env to match the box's
    old feed exactly). The script writes a valid partial file at its deadline, and
    _upload_boards publishes whatever landed in OUTPUT_DIR, so a slow Yahoo day
    still ships the tickers it finished."""
    import json as _json
    import tempfile

    try:
        _sync_artifacts()
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"artifact sync failed: {exc}"}
    for model in ("lstm_5d", "lstm_jackpot"):
        if not (DIV / "artifacts" / model / "torch" / "model.pt").exists():
            return {"ok": False, "error": f"missing artifacts/{model}/torch/model.pt after sync (upload the torch bundles to {ARTIFACTS_S3_URI})"}

    env = dict(os.environ)
    env.setdefault("DATABASE_URL", "postgresql://unused:unused@127.0.0.1:5432/none")
    env.setdefault("DATA_SOURCE", "yahoo")
    env.setdefault("TORCH_NUM_THREADS", "1")
    env["STOCK_PREDICTIONS_PRODUCER"] = "runpod"

    tickers = payload.get("tickers") or []
    if isinstance(tickers, str):
        tickers = [t.strip() for t in tickers.split(",") if t.strip()]
    models = payload.get("models") or []
    if isinstance(models, str):
        models = [m.strip() for m in models.split(",") if m.strip()]
    universe = str(payload.get("universe") or "core")
    workers = int(payload.get("workers") or os.getenv("STOCK_PREDICTIONS_WORKERS", "4"))
    deadline = int(payload.get("deadline_seconds") or STOCK_PREDICTIONS_DEADLINE_SEC)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Smoke runs (payload.limit) write a differently named file so they never
    # overwrite the served stock_predictions_latest.json in S3.
    out_name = os.path.basename(str(payload.get("output_name") or "stock_predictions_latest.json"))
    if not out_name.endswith(".json"):
        out_name += ".json"
    output = OUTPUT_DIR / out_name
    cmd = ["python", "-u", "scripts/export_stock_predictions.py", "--universe", universe,
           "--output", str(output), "--workers", str(workers), "--deadline-seconds", str(deadline)]
    if models:
        cmd += ["--models", ",".join(str(m) for m in models)]
    if payload.get("homepage_tickers"):
        cmd += ["--homepage-tickers", ",".join(str(t).upper() for t in payload["homepage_tickers"])]
    if payload.get("limit"):
        cmd += ["--limit", str(int(payload["limit"]))]
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
        fh.write("\n".join(str(t).upper() for t in tickers))
        tickers_file = fh.name
    if tickers:
        cmd += ["--tickers-file", tickers_file]

    start = time.time()
    rc, log = _run(cmd, DIV, STOCK_PREDICTIONS_TIMEOUT_SEC, env=env)
    summary = {}
    if output.exists():
        try:
            d = _json.loads(output.read_text())
            summary = {k: d.get(k) for k in ("generated_at", "requested", "succeeded", "failed", "truncated",
                                               "duration_seconds", "data_source", "options_source", "models")}
        except Exception as exc:  # noqa: BLE001
            summary = {"parse_error": str(exc)}
    try:
        boards = _upload_boards(start, failed=rc != 0)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "exit_code": rc, "summary": summary, "boards": [],
                "error": f"upload failed: {exc}", "log_tail": log[-1500:]}
    ok = rc == 0 and out_name in boards and (summary.get("succeeded") or 0) > 0
    return {"ok": ok, "exit_code": rc, "summary": summary, "boards": boards, "output_name": out_name,
            "extra_tickers": len(tickers), "log_tail": log[-1500:]}


def handler(job):
    payload = job.get("input") or {}
    if not isinstance(payload, dict):
        raise ValueError("job.input must be an object")
    jtype = str(payload.get("type") or "sports_export").lower()

    if jtype == "health":
        rc, out = _run(["aws", "--version"], REPO, 30)
        return {"ok": rc == 0, "aws_cli": out.strip()[:120], "sports": sorted(SPORTS),
                "types": ["sports_export", "stock_predictions", "options_archive", "train", "health"],
                "bucket": S3_BUCKET, "build": HANDLER_BUILD}

    if jtype == "stock_predictions":
        return _stock_predictions(payload)

    if jtype == "options_archive":
        return _options_archive(payload)

    if jtype == "train":
        return _train(payload)

    if jtype == "sports_export":
        sports = payload.get("sports")
        if not sports:
            one = payload.get("sport")
            sports = [one] if one else ["mlb"]
        if isinstance(sports, str):
            sports = [sports]
        if [s.lower() for s in sports] == ["all"]:
            sports = list(SPORTS)
        results = [_export_one(str(s).lower()) for s in sports]
        return {"ok": all(r.get("ok") for r in results), "results": results}

    raise ValueError(f"Unsupported type: {jtype!r} (expected sports_export | stock_predictions | options_archive | train | health)")



# RunPod runs this file as the container CMD (`python -u /work/handler.py`), so the
# serverless loop starts exactly as before. run_local.py imports the module instead
# (ops/run_worker_local.sh, WORKER_RUNNER=local on the web box) and calls handler()
# directly, which must not start the RunPod loop.
if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
