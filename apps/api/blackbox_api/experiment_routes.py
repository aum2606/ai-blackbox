"""/v1/experiments: submit, read, results and cancel. The model itself runs only in the worker."""

from collections.abc import Callable
from dataclasses import asdict
from functools import lru_cache
from typing import Any

from demo_rag.experiments import submit_experiment
from experiment_engine.manifest import Encoder, Manifest
from fastapi import APIRouter
from instrumentation.plan import MODEL_ID, MODEL_REVISION
from run_registry import experiments as registry
from sqlalchemy import Connection, Engine

from blackbox_api.errors import ApiError
from blackbox_api.schemas import (
    AttemptOut,
    ErrorOut,
    ExperimentOut,
    ExperimentRequest,
    ResultsOut,
    SummaryOut,
    TrialOut,
)

TokenizerFactory = Callable[[], Encoder]
_ERRORS: dict[int | str, dict[str, Any]] = {404: {"model": ErrorOut}}


@lru_cache(maxsize=1)
def load_encoder() -> Encoder:
    """The pinned tokenizer only: no model weights are loaded in the API process."""
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    except (ImportError, OSError) as err:  # no neural group, or not downloaded yet
        raise ApiError(
            503, "MODEL_ASSET_UNAVAILABLE", "the pinned tokenizer could not be loaded"
        ) from err
    return lambda text: [int(t) for t in tokenizer(text)["input_ids"]]


def _out(conn: Connection, record: registry.ExperimentRecord) -> ExperimentOut:
    return ExperimentOut(
        id=record.id,
        status=record.status,  # type: ignore[arg-type]  # constrained by the table CHECK
        manifest_sha256=record.manifest_sha256,
        manifest=Manifest.model_validate_json(record.manifest_json),
        created_at=record.created_at,
        updated_at=record.updated_at,
        attempts=[AttemptOut.model_validate(asdict(a)) for a in registry.attempts(conn, record.id)],
    )


def _require(conn: Connection, experiment_id: str) -> registry.ExperimentRecord:
    record = registry.get(conn, experiment_id)
    if record is None:
        raise ApiError(404, "EXPERIMENT_NOT_FOUND", f"unknown experiment {experiment_id!r}")
    return record


def experiment_router(engine: Engine, tokenizer_factory: TokenizerFactory) -> APIRouter:
    router = APIRouter(prefix="/v1/experiments")

    @router.post("", status_code=202, response_model=ExperimentOut, responses=_ERRORS)
    def create_experiment(body: ExperimentRequest) -> ExperimentOut:
        """Validate and store the full manifest, then queue it. A duplicate returns the original."""
        record, _ = submit_experiment(
            engine,
            tokenizer_factory(),
            case_id=body.case_id,
            layer=body.layer,
            site=body.site,
            question_variant=body.question_variant,
            repeats=body.repeats,
            base_seed=body.base_seed,
        )
        with engine.connect() as conn:
            return _out(conn, record)

    @router.get("", response_model=list[ExperimentOut])
    def list_experiments(case_id: str | None = None) -> list[ExperimentOut]:
        with engine.connect() as conn:
            return [_out(conn, r) for r in registry.list_experiments(conn, case_id)]

    @router.get("/{experiment_id}", response_model=ExperimentOut, responses=_ERRORS)
    def get_experiment(experiment_id: str) -> ExperimentOut:
        with engine.connect() as conn:
            return _out(conn, _require(conn, experiment_id))

    @router.get("/{experiment_id}/results", response_model=ResultsOut, responses=_ERRORS)
    def get_results(experiment_id: str) -> ResultsOut:
        with engine.connect() as conn:
            record = _require(conn, experiment_id)
            done = [a for a in registry.attempts(conn, experiment_id) if a.status == "completed"]
            if not done:
                raise ApiError(404, "RESULTS_NOT_AVAILABLE", f"status is {record.status}")
            attempt = done[-1]
            trials = registry.trials_for(conn, attempt.id)
        manifest = Manifest.model_validate_json(record.manifest_json)
        summary = SummaryOut.model_validate(attempt.summary)
        controls = "controls passed" if summary.controls_passed else "a control FAILED"
        return ResultsOut(
            experiment_id=experiment_id,
            attempt_number=attempt.attempt_number,
            claim=(
                f"Patching layer {manifest.intervention.layer} at {manifest.intervention.site}"
                f" changed the metric by {summary.delta_patch:+.3f} in this setup ({controls})."
            ),
            summary=summary,
            trials=[TrialOut.model_validate({**asdict(t), "metric": t.metric}) for t in trials],
            result_artifact_id=attempt.result_artifact_id,
        )

    @router.post("/{experiment_id}/cancel", response_model=ExperimentOut, responses=_ERRORS)
    def cancel_experiment(experiment_id: str) -> ExperimentOut:
        with engine.begin() as conn:
            _require(conn, experiment_id)
            try:
                registry.request_cancel(conn, experiment_id)
            except registry.NotCancellableError as err:
                raise ApiError(409, "NOT_CANCELLABLE", "the experiment has already ended") from err
            return _out(conn, _require(conn, experiment_id))

    return router
