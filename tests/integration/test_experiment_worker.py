"""Experiment lifecycle and runner against a stub model (no torch)."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from demo_rag.backends import Backend
from demo_rag.experiments import experiment_inputs
from evidence_store.artifacts import get_verified
from experiment_engine.manifest import Manifest, resolve_manifest
from experiment_engine.summary import summarize
from experiment_worker.drain import drain
from experiment_worker.experiments import run_experiment_once, sweep
from run_registry import experiments
from sqlalchemy import Engine
from stubs import StubCaptureAdapter, StubModel, StubSAE, seed_capture_job, token


def _manifest(**changes: Any) -> Manifest:
    inputs = experiment_inputs("case_0007")
    kwargs: dict[str, Any] = {
        "case_id": "case_0007",
        "question_variant": 0,
        "fixture_manifest_sha256": inputs.fixture_manifest_sha256,
        "clean_prompt": inputs.clean_prompt,
        "corrupt_prompt": inputs.corrupt_prompt,
        "clean_cap": inputs.clean_cap,
        "stale_cap": inputs.stale_cap,
        "layer": 3,
        "site": "first_divergent",
        "repeats": 5,
        "base_seed": 42,
        "encode": StubModel().tokenize,
    }
    kwargs.update(changes)
    return resolve_manifest(**kwargs)[0]


def _submit(engine: Engine, manifest: Manifest) -> str:
    with engine.begin() as conn:
        record, _ = experiments.submit(
            conn,
            manifest_json=manifest.canonical_json(),
            manifest_sha256=manifest.sha256,
            protocol_version=manifest.protocol_version,
        )
    return record.id


def _state(engine: Engine, experiment_id: str) -> tuple[str, list[experiments.AttemptRecord]]:
    with engine.connect() as conn:
        record = experiments.get(conn, experiment_id)
        assert record is not None
        return record.status, experiments.attempts(conn, experiment_id)


def test_completed_experiment_stores_every_trial_and_a_recomputable_summary(
    engine: Engine, artifact_root: Path
) -> None:
    experiment_id = _submit(engine, _manifest())
    result = run_experiment_once(engine, artifact_root, StubModel)
    assert (result.job_id, result.status) == (experiment_id, "completed")

    status, (attempt,) = _state(engine, experiment_id)
    assert status == "completed" and attempt.summary is not None
    assert attempt.summary["delta_patch"] == 2.0
    assert attempt.summary["recovery"] == pytest.approx(2 / 3)
    assert attempt.summary["sham_delta_max_abs"] == 0.0 and attempt.summary["controls_passed"]
    assert attempt.summary["random_site"]["values"] == [0.0] * 5
    assert attempt.alignment is not None
    assert attempt.alignment["clean_position"] == attempt.alignment["corrupt_position"]
    with engine.connect() as conn:
        trials = experiments.trials_for(conn, attempt.id)
        stored = json.loads(get_verified(conn, artifact_root, str(attempt.result_artifact_id)))
    assert len(trials) == 25 and summarize(trials) == attempt.summary
    assert stored["summary"] == attempt.summary and len(stored["trials"]) == 25


def test_duplicate_submission_returns_the_same_experiment_without_a_new_attempt(
    engine: Engine, artifact_root: Path
) -> None:
    first = _submit(engine, _manifest())
    assert _submit(engine, _manifest()) == first
    run_experiment_once(engine, artifact_root, StubModel)
    assert _submit(engine, _manifest()) == first  # completed: results are kept, not re-queued
    status, attempts = _state(engine, first)
    assert status == "completed" and len(attempts) == 1
    assert run_experiment_once(engine, artifact_root, StubModel).status == "idle"


def test_a_failed_experiment_is_retried_as_a_new_attempt(
    engine: Engine, artifact_root: Path
) -> None:
    def unavailable() -> StubModel:
        raise OSError("no network")

    experiment_id = _submit(engine, _manifest())
    result = run_experiment_once(engine, artifact_root, unavailable)
    assert (result.status, result.error_type) == ("failed", "MODEL_ASSET_UNAVAILABLE")
    assert _submit(engine, _manifest()) == experiment_id
    run_experiment_once(engine, artifact_root, StubModel)
    status, attempts = _state(engine, experiment_id)
    assert status == "completed"
    assert [(a.attempt_number, a.status) for a in attempts] == [(1, "failed"), (2, "completed")]


class _OutOfMemory(StubModel):
    def layer_outputs(self, token_ids: list[int], layers: set[int]) -> tuple[Any, dict[int, Any]]:
        raise MemoryError


class _DifferentTokenizer(StubModel):
    def tokenize(self, prompt: str) -> list[int]:
        return [token(word) + 1 for word in prompt.split()]


@pytest.mark.parametrize(
    ("adapter", "status", "error"),
    [
        (_OutOfMemory, "blocked_resource", "OUT_OF_MEMORY"),
        (_DifferentTokenizer, "failed", "MANIFEST_MISMATCH"),
    ],
)
def test_failures_are_structured_and_store_no_trials(
    engine: Engine,
    artifact_root: Path,
    adapter: Callable[[], StubModel],
    status: str,
    error: str,
) -> None:
    experiment_id = _submit(engine, _manifest())
    result = run_experiment_once(engine, artifact_root, adapter)
    assert (result.status, result.error_type) == (status, error)
    _, (attempt,) = _state(engine, experiment_id)
    with engine.connect() as conn:
        assert experiments.trials_for(conn, attempt.id) == []


def test_cancel_stops_a_queued_experiment_at_once(engine: Engine, artifact_root: Path) -> None:
    experiment_id = _submit(engine, _manifest())
    with engine.begin() as conn:
        experiments.request_cancel(conn, experiment_id)
    status, (attempt,) = _state(engine, experiment_id)
    assert (status, attempt.status, attempt.error_type) == ("cancelled", "cancelled", "CANCELLED")
    assert run_experiment_once(engine, artifact_root, StubModel).status == "idle"


def test_cancel_while_running_stops_between_repeats_and_stores_nothing(
    engine: Engine, artifact_root: Path
) -> None:
    experiment_id = _submit(engine, _manifest())

    def cancel_once() -> None:
        with engine.begin() as conn:
            if not experiments.cancel_requested(conn, experiment_id):
                experiments.request_cancel(conn, experiment_id)

    result = run_experiment_once(engine, artifact_root, lambda: StubModel(cancel_once))
    assert (result.status, result.error_type) == ("cancelled", "CANCELLED")
    _, (attempt,) = _state(engine, experiment_id)
    with engine.connect() as conn:
        assert experiments.trials_for(conn, attempt.id) == []
    with engine.begin() as conn, pytest.raises(experiments.NotCancellableError):
        experiments.request_cancel(conn, experiment_id)


def test_an_experiment_left_running_by_a_dead_worker_is_marked_interrupted(
    engine: Engine, artifact_root: Path
) -> None:
    experiment_id = _submit(engine, _manifest())
    with engine.begin() as conn:
        assert experiments.claim_next(conn) is not None
        assert experiments.claim_next(conn) is None
    assert run_experiment_once(engine, artifact_root, StubModel).status == "idle"
    status, (attempt,) = _state(engine, experiment_id)
    assert (status, attempt.error_type) == ("failed", "WORKER_INTERRUPTED")


def test_time_budget_is_enforced_between_repeats(engine: Engine, artifact_root: Path) -> None:
    experiment_id = _submit(engine, _manifest())
    result = run_experiment_once(engine, artifact_root, StubModel, timeout_seconds=-1)
    assert (result.status, result.error_type) == ("failed", "JOB_TIMEOUT")
    assert _state(engine, experiment_id)[0] == "failed"


def test_sweep_queues_one_experiment_per_layer_and_site_and_is_idempotent(engine: Engine) -> None:
    sites = ["first_divergent", "suffix:1"]
    first = sweep(engine, StubModel().tokenize, case_id="case_0007", sites=sites)
    assert len(first) == 12 and all(created for _, created in first)
    again = sweep(engine, StubModel().tokenize, case_id="case_0007", sites=sites)
    assert [i for i, _ in again] == [i for i, _ in first]
    assert not any(created for _, created in again)


class _Both(StubModel, StubCaptureAdapter):
    """One object that can capture and patch, like the real adapter."""


def test_drain_runs_everything_queued_with_one_model_load(
    engine: Engine, artifact_root: Path, stub_backend: Backend
) -> None:
    sweep(engine, StubModel().tokenize, case_id="case_0007", sites=["first_divergent"])
    seed_capture_job(engine, artifact_root, stub_backend)
    loads: list[int] = []

    def factory() -> _Both:
        loads.append(1)
        return _Both()

    counts = drain(engine, artifact_root, factory, sae_factory=StubSAE)
    assert counts == {"completed": 7}  # 1 capture + 6 experiments
    assert loads == [1]
    assert drain(engine, artifact_root, factory) == {}
