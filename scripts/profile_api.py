"""In-process API latency on an evaluation database (RQ4): 200 requests per endpoint, no network.

Run: ``uv run python scripts/profile_api.py <workdir> <out.json>`` (the evaluation work directory).
"""

import json
import sys
import time
from pathlib import Path

from blackbox_api.app import create_app
from evidence_store.engine import make_engine
from fastapi.testclient import TestClient
from sqlalchemy import text

REQUESTS = 200


def main(workdir: str, out: str) -> int:
    work = Path(workdir)
    engine = make_engine(f"sqlite:///{work / 'blackbox.db'}")
    client = TestClient(create_app(engine, work / "artifacts"))
    with engine.connect() as conn:
        run_id = conn.execute(text("SELECT id FROM runs ORDER BY id LIMIT 1")).scalar_one()
        invocation_id = conn.execute(
            text("SELECT id FROM model_invocations WHERE run_id = :r"), {"r": run_id}
        ).scalar_one()
        artifact_id = conn.execute(text("SELECT artifact_id FROM documents LIMIT 1")).scalar_one()
        measurement_id = conn.execute(text("SELECT id FROM measurements LIMIT 1")).scalar_one()
        experiment_id = conn.execute(
            text("SELECT id FROM experiments WHERE status = 'completed' LIMIT 1")
        ).scalar_one()
    paths = {
        "GET /v1/runs/{id}": f"/v1/runs/{run_id}",
        "GET /v1/invocations/{id}": f"/v1/invocations/{invocation_id}",
        "GET /v1/artifacts/{id}": f"/v1/artifacts/{artifact_id}",
        "GET /v1/invocations/{id}/measurements": f"/v1/invocations/{invocation_id}/measurements",
        "GET /v1/measurements/{id}/features": f"/v1/measurements/{measurement_id}/features",
        "GET /v1/experiments/{id}": f"/v1/experiments/{experiment_id}",
        "GET /v1/experiments/{id}/results": f"/v1/experiments/{experiment_id}/results",
        "GET /v1/runs/{id}/findings": f"/v1/runs/{run_id}/findings",
    }
    profile = {}
    for name, path in paths.items():
        client.get(path)  # warm-up
        times = []
        for _ in range(REQUESTS):
            start = time.perf_counter()
            response = client.get(path)
            times.append((time.perf_counter() - start) * 1000)
            if response.status_code != 200:
                print(f"{name}: HTTP {response.status_code}")
                return 1
        times.sort()
        profile[name] = {
            "p50_ms": times[len(times) // 2],
            "p95_ms": times[int(0.95 * len(times))],
            "max_ms": times[-1],
        }
        print(f"{name}: p95 {profile[name]['p95_ms']:.1f} ms")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(
        json.dumps(
            {"requests_per_endpoint": REQUESTS, "in_process": True, "endpoints": profile}, indent=1
        )
        + "\n",
        encoding="utf-8",
    )
    engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
