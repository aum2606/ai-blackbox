"""Phase 6 exit test: a published report reproduces on an empty database from pinned inputs.

Needs the neural group, the pinned model and SAE: `uv run pytest -m neural`.
"""

from pathlib import Path

import pytest

pytest.importorskip("torch")
from blackbox_api.app import create_app  # noqa: E402
from demo_rag.pipeline import run_case  # noqa: E402
from demo_rag.pythia_backend import PythiaBackend  # noqa: E402
from experiment_worker.experiments import run_experiment_once  # noqa: E402
from experiment_worker.reproduce import Models, reproduce  # noqa: E402
from experiment_worker.worker import run_once  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from feature_analysis.sae import TopKSAE  # noqa: E402
from reporting.report import Report  # noqa: E402
from sqlalchemy import Engine  # noqa: E402
from trace_ingest.exporter import make_tracer_provider  # noqa: E402

pytestmark = pytest.mark.neural


def test_export_then_reproduce_on_an_empty_database(
    engine: Engine, other_engine: Engine, artifact_root: Path, tmp_path: Path
) -> None:
    backend = PythiaBackend()
    sae = TopKSAE.from_pretrained(3)
    tracer = make_tracer_provider(engine).get_tracer("test")
    run_id = run_case(
        engine,
        tracer,
        artifact_root,
        "case_0007",
        "stale_version",
        capture_content=True,
        backend=backend,
    ).run_id
    client = TestClient(create_app(engine, artifact_root))
    invocation = client.get(f"/v1/runs/{run_id}").json()["invocations"][0]["id"]
    client.post(
        f"/v1/invocations/{invocation}/captures",
        json={"hooks": ["blocks.3.hook_resid_post"], "token_positions": [-5], "sae": True},
    )
    assert (
        run_once(engine, artifact_root, lambda: backend.adapter, sae_factory=lambda _: sae).status
        == "completed"
    )
    for layer, site in ((0, "first_divergent"), (4, "suffix:1")):
        body = {"case_id": "case_0007", "layer": layer, "site": site}
        assert client.post("/v1/experiments", json=body).status_code == 202
        result = run_experiment_once(engine, artifact_root, lambda: backend.adapter)
        assert result.status == "completed"

    created = client.post("/v1/reports", json={"run_id": run_id}).json()
    # Only the downloaded file is used from here on.
    published = client.get(f"/v1/reports/{created['id']}").content
    report = Report.model_validate_json(published)
    assert report.report_sha256 == created["report_sha256"] == report.computed_sha256()
    assert len(report.experiments) == 2 and report.missing_data
    assert all(m.verified for m in report.measurements)
    markdown = client.get(f"/v1/reports/{created['id']}/markdown").text
    assert report.report_sha256 in markdown

    models = Models(
        patch=lambda: backend.adapter,
        capture=lambda: backend.adapter,
        sae=lambda _: sae,
        encode=backend.adapter.tokenize,
    )
    checks = reproduce(report, other_engine, tmp_path / "again", models)
    assert checks and all(c.ok for c in checks), [c for c in checks if not c.ok]
    names = " ".join(c.name for c in checks)
    assert "delta_patch" in names and "feature IDs" in names
