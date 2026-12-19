"""Torch-free stand-ins shared by several test modules."""

import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from demo_rag.backends import Backend
from demo_rag.experiments import submit_experiment
from demo_rag.pipeline import run_case
from experiment_worker.experiments import run_experiment_once
from experiment_worker.worker import run_once
from feature_analysis.release import SAE_RELEASE, SAE_REVISION, FeatureEncoding
from instrumentation.plan import (
    CaptureData,
    CapturedMeasurement,
    CapturePlan,
    build_plan,
    hook_layer,
)
from run_registry import captures, features
from sqlalchemy import Engine, text
from trace_ingest.exporter import make_tracer_provider


def token(word: str) -> int:
    return int(hashlib.sha256(word.encode()).hexdigest()[:7], 16)


class StubModel:
    """One token per word. Patching a clean residual into the cap position moves the metric."""

    def __init__(self, on_forward: Callable[[], None] | None = None) -> None:
        self.on_forward = on_forward

    def tokenize(self, prompt: str) -> list[int]:
        return [token(word) for word in prompt.split()]

    def layer_outputs(self, token_ids: list[int], layers: set[int]) -> tuple[Any, dict[int, Any]]:
        if self.on_forward:
            self.on_forward()
        which = "clean" if token("800") in token_ids else "stale"
        target = 3.0 if which == "clean" else 0.0
        logits = [{token("800"): target, token("500"): 1.0}]
        return logits, {layer: [(which, i) for i in range(len(token_ids))] for layer in layers}

    def patched_logits(self, token_ids: list[int], layer: int, position: int, vector: Any) -> Any:
        which, source = vector
        cap_position = token_ids.index(token("500"))
        helps = which == "clean" and position == cap_position == source
        return {token("800"): 2.0 if helps else 0.0, token("500"): 1.0}


class StubCaptureAdapter:
    """Replays the StubBackend's 5 tokens [1,2,3 | 4,5]; greedy choices match its output."""

    def capture(self, token_ids: list[int], plan: CapturePlan) -> CaptureData:
        return CaptureData(
            measurements=[
                CapturedMeasurement(
                    "activation",
                    hook,
                    hook_layer(hook),
                    position,
                    "float32",
                    [512],
                    f"tensor-{position}".encode(),
                    {"l2_norm": 1.0 + position, "mean": 0.0, "max_abs": 1.0},
                )
                for hook in plan.hooks
                for position in plan.positions
            ],
            argmax_ids=[0, 0, 4, 5, 0],
            max_logit_diff=0.0,
            runtime={"mode": "teacher_forced", "device": "cpu"},
        )


class StubSAE:
    def __init__(self, layer: int) -> None:
        self.layer = layer

    def encode_payload(self, payload: bytes) -> FeatureEncoding:
        return FeatureEncoding(((7, 1.5), (9, 0.5), (11, 0.25)), 0.1, 0.2, 3.0)


def seed_capture_job(engine: Engine, root: Path, backend: Backend) -> str:
    """A run with a queued (not yet executed) SAE capture job; returns the run ID."""
    tracer = make_tracer_provider(engine).get_tracer("test")
    run_id = run_case(
        engine, tracer, root, "case_0007", "stale_version", capture_content=True, backend=backend
    ).run_id
    plan = build_plan(["blocks.3.hook_resid_post"], [2], include_logits=False, n_tokens=5, sae=True)
    with engine.begin() as conn:
        invocation = conn.execute(
            text("SELECT id FROM model_invocations WHERE run_id = :r"), {"r": run_id}
        ).scalar_one()
        captures.create_job(
            conn, invocation_id=invocation, plan_json=plan.canonical_json(), plan_sha256=plan.sha256
        )
    return run_id


def seed_full_run(engine: Engine, root: Path, backend: Backend) -> str:
    """A run with capture, SAE features, a label and one completed experiment."""
    run_id = seed_capture_job(engine, root, backend)
    with engine.begin() as conn:
        features.upsert_annotation(
            conn,
            sae_release=SAE_RELEASE,
            sae_revision=SAE_REVISION,
            layer=3,
            feature_id=7,
            label='tokens: " cap" x5',
            labeling_method="fixture_max_activation_v1",
            evidence=[{"case_id": "case_0007"}],
            corpus_sha256="c" * 64,
        )
    run_once(engine, root, StubCaptureAdapter, sae_factory=StubSAE)
    submit_experiment(
        engine, StubModel().tokenize, case_id="case_0007", layer=3, site="first_divergent"
    )
    run_experiment_once(engine, root, StubModel)
    return run_id


class StubBoth(StubModel, StubCaptureAdapter):
    """One object that can capture and patch, like the real adapter."""
