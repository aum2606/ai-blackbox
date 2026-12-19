"""Rust gate evidence (ADD §15): is trace persistence slow because of Python, or because of SQLite?

Compares the pipeline's span/event persistence (SQLAlchemy and Python) with the floor any language
shares: the same number of single-row transactions through the raw sqlite3 C module.

Run: ``uv run python scripts/profile_ingest.py evaluation/v1/ingest_profile.json``
"""

import json
import sqlite3
import statistics
import sys
import tempfile
import time
from pathlib import Path

from demo_rag.pipeline import run_case
from evidence_store.engine import make_engine, upgrade_database
from trace_ingest.exporter import make_tracer_provider
from trace_ingest.timing import INGEST

RUNS = 40
TRANSACTIONS_PER_RUN = 5  # 3 spans exported one at a time, plus 2 events


def main(out: str) -> int:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
        database = Path(scratch) / "ingest.db"
        url = f"sqlite:///{database}"
        upgrade_database(url)
        engine = make_engine(url)
        tracer = make_tracer_provider(engine).get_tracer("profile")
        walls, ingests = [], []
        for _ in range(RUNS):
            before, start = INGEST.total, time.perf_counter()
            run_case(engine, tracer, Path(scratch) / "a", "case_0007", "stale_version")
            walls.append((time.perf_counter() - start) * 1000)
            ingests.append((INGEST.total - before) * 1000)
        engine.dispose()

        raw = sqlite3.connect(database, isolation_level=None)
        raw.execute("PRAGMA journal_mode=WAL")
        floors = []
        for i in range(RUNS):
            start = time.perf_counter()
            for j in range(TRANSACTIONS_PER_RUN):
                raw.execute("BEGIN")
                raw.execute(
                    "INSERT INTO trace_events (event_id, schema_version, event_type,"
                    " evidence_class, occurred_at, run_id, trace_id, span_id, known_type,"
                    " payload_json, provenance_json) SELECT ?, '0.1.0', 'x', 'observed', 't',"
                    " id, 't', 's', 0, '{}', '{}' FROM runs LIMIT 1",
                    (f"floor-{i}-{j}",),
                )
                raw.execute("COMMIT")
            floors.append((time.perf_counter() - start) * 1000)
        raw.close()

    result = {
        "runs": RUNS,
        "fixture_run_wall_ms_median": statistics.median(walls),
        "pipeline_ingest_ms_median": statistics.median(ingests),
        "pipeline_ingest_ms_p95": sorted(ingests)[int(0.95 * RUNS)],
        "ingest_share_of_fixture_run": statistics.median(ingests) / statistics.median(walls),
        "raw_sqlite_floor_ms_median": statistics.median(floors),
        "python_overhead_over_floor_ms": statistics.median(ingests) - statistics.median(floors),
        "transactions_per_run": TRANSACTIONS_PER_RUN,
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for key, value in result.items():
        print(f"{key}: {value:.3f}" if isinstance(value, float) else f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
