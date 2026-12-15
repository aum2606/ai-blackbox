"""Phase 4 exit test: repeated SAE encoding agrees, and every shown label traces to its source.

Needs the neural group, the pinned model and SAE: `uv run pytest -m neural` (about two minutes).
"""

from pathlib import Path

import pytest

pytest.importorskip("torch")
from blackbox_api.app import create_app  # noqa: E402
from demo_rag.corpus import corpus_prompts  # noqa: E402
from demo_rag.pipeline import run_case  # noqa: E402
from demo_rag.pythia_backend import PythiaBackend  # noqa: E402
from evidence_store.artifacts import get_verified  # noqa: E402
from experiment_worker.__main__ import load_prompt_encoder  # noqa: E402
from experiment_worker.annotate import annotate  # noqa: E402
from experiment_worker.worker import run_once  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from feature_analysis.sae import TopKSAE  # noqa: E402
from sqlalchemy import Engine  # noqa: E402
from trace_ingest.exporter import make_tracer_provider  # noqa: E402

pytestmark = pytest.mark.neural
LAYER = 3


def test_features_repeat_and_labels_resolve_to_their_source(
    engine: Engine, artifact_root: Path
) -> None:
    backend = PythiaBackend()
    tracer = make_tracer_provider(engine).get_tracer("test")
    run = run_case(
        engine, tracer, artifact_root, "case_0007", "none", capture_content=True, backend=backend
    )
    client = TestClient(create_app(engine, artifact_root))
    invocation = client.get(f"/v1/runs/{run.run_id}").json()["invocations"][0]["id"]
    # The run generates 4 tokens, so -5 counted from the end is the final prompt token.
    job = client.post(
        f"/v1/invocations/{invocation}/captures",
        json={"hooks": [f"blocks.{LAYER}.hook_resid_post"], "token_positions": [-5], "sae": True},
    )
    assert job.status_code == 202
    sae = TopKSAE.from_pretrained(LAYER)
    assert (
        run_once(
            engine, artifact_root, lambda: backend.adapter, sae_factory=lambda _layer: sae
        ).status
        == "completed"
    )

    (measurement,) = client.get(f"/v1/invocations/{invocation}/measurements").json()
    assert measurement["final_prompt_token"] is True
    shown = client.get(f"/v1/measurements/{measurement['id']}/features").json()

    # 1. Re-encoding the stored activation reproduces the stored features.
    with engine.connect() as conn:
        payload = get_verified(conn, artifact_root, measurement["artifact_id"])
    again = sae.encode_payload(payload)
    assert [f for f, _ in again.features] == [f["feature_id"] for f in shown["features"]]
    for (_, value), feature in zip(again.features, shown["features"], strict=True):
        assert value == pytest.approx(feature["value"], abs=1e-6)

    # 2. Every label traces to fixture text whose re-encoding gives the recorded value.
    encode = load_prompt_encoder(LAYER)
    prompts = corpus_prompts()
    annotate(engine, prompts, encode, LAYER)
    labelled = client.get(f"/v1/measurements/{measurement['id']}/features").json()["features"]
    by_key = {(p.case_id, p.question_variant, p.document_version): p.prompt for p in prompts}
    cache: dict[str, list[tuple[str, list[tuple[int, float]]]]] = {}
    checked = 0
    for feature in labelled:
        annotation = feature["annotation"]
        assert annotation is not None and annotation["status"] == "unverified"
        for context in annotation["evidence"]:
            prompt = by_key[
                (context["case_id"], context["question_variant"], context["document_version"])
            ]
            positions = cache.setdefault(prompt, encode(prompt))
            token, active = positions[context["position"]]
            assert token == context["token"]
            assert dict(active)[feature["feature_id"]] == pytest.approx(context["value"], abs=1e-4)
            checked += 1
    assert checked >= len(labelled)
