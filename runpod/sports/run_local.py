"""Run one worker job on the local machine, without RunPod.

ops/run_worker_local.sh (WORKER_RUNNER=local on the web box) runs this inside the
same image RunPod builds from runpod/sports/Dockerfile, so the code path, the S3
exchange and the outputs are identical to a RunPod job:

    docker run ... seekingbeta-worker:<tag> python -u /work/run_local.py '<job json>'

The job JSON is RunPod's request body ({"input": {...}}) or just the input object.
Everything the handler and its subprocesses print goes to stderr; the handler's
return value is written as ONE JSON line on stdout.

Exit codes mirror RunPod job states:
    0  handler returned (RunPod COMPLETED; read "ok" in the JSON)
    1  handler raised   (RunPod FAILED)
    2  bad input
"""
from __future__ import annotations

import json
import os
import sys
import traceback
import uuid


def _parse_job(raw: str) -> dict:
    job = json.loads(raw)
    if not isinstance(job, dict):
        raise ValueError("job must be a JSON object")
    if "input" not in job:
        job = {"input": job}
    job.setdefault("id", f"local-{uuid.uuid4().hex[:12]}")
    return job


def main(argv: list[str]) -> int:
    # Keep the real stdout for the result line only. Point fd 1 at stderr so the
    # handler's prints AND any subprocess that inherits stdout land in the log.
    result_out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    if len(argv) != 2:
        result, rc = {"ok": False, "error": "usage: run_local.py '<job json>'"}, 2
    else:
        try:
            job = _parse_job(argv[1])
        except (ValueError, json.JSONDecodeError) as exc:
            result, rc = {"ok": False, "error": f"invalid job: {exc}"}, 2
        else:
            try:
                # handler.py sits next to this file (/work in the image); it starts the
                # RunPod loop only under __main__, so importing it is side-effect free.
                import handler

                result, rc = handler.handler(job), 0
            except Exception as exc:  # noqa: BLE001 - report like a FAILED RunPod job
                traceback.print_exc()
                result, rc = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 1

    result_out.write(json.dumps(result, default=str) + "\n")
    result_out.flush()
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv))
