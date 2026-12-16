"""Phase 5 exit test: a reproducible intervention, a sham at baseline, and refusals made visible.

Needs the neural group and the pinned model: `uv run pytest -m neural`.
"""

from pathlib import Path

import pytest

pytest.importorskip("torch")
from blackbox_api.app import create_app  # noqa: E402
from experiment_worker.experiments import run_experiment_once  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from instrumentation.pythia import PythiaAdapter  # noqa: E402
from run_registry import experiments  # noqa: E402
from sqlalchemy import Engine  # noqa: E402

pytestmark = pytest.mark.neural
BODY = {"case_id": "case_0007", "layer": 3, "site": "first_divergent"}


def test_patch_is_reproducible_controls_hold_and_exclusions_are_visible(
    engine: Engine, other_engine: Engine, artifact_root: Path
) -> None:
    adapter = PythiaAdapter()
    client = TestClient(create_app(engine, artifact_root))
    experiment = client.post("/v1/experiments", json=BODY).json()
    assert run_experiment_once(engine, artifact_root, lambda: adapter).status == "completed"
    results = client.get(f"/v1/experiments/{experiment['id']}/results").json()
    summary = results["summary"]

    values = summary["delta_patch_values"]
    assert len(values) == 5 and max(values) - min(values) < 1e-6  # identical across repeats
    assert summary["sham_delta_max_abs"] <= 1e-5 and summary["controls_passed"]
    assert len(summary["random_site"]["values"]) == 5  # reported for every repeat, unfiltered
    assert len(results["trials"]) == 25

    # Re-execution from the stored manifest alone, on an empty database, gives the same effect.
    with engine.connect() as conn:
        stored = experiments.get(conn, experiment["id"])
    assert stored is not None
    with other_engine.begin() as conn:
        again, _ = experiments.submit(
            conn,
            manifest_json=stored.manifest_json,
            manifest_sha256=stored.manifest_sha256,
            protocol_version="0.1.0",
        )
    assert run_experiment_once(other_engine, artifact_root, lambda: adapter).status == "completed"
    with other_engine.connect() as conn:
        (attempt,) = experiments.attempts(conn, again.id)
    assert attempt.summary is not None
    assert attempt.summary["delta_patch"] == pytest.approx(summary["delta_patch"], abs=1e-6)

    refused = client.post("/v1/experiments", json={**BODY, "case_id": "case_0008"})
    assert refused.status_code == 422
    assert refused.json()["error"]["code"] == "METRIC_TOKENS_INVALID"
