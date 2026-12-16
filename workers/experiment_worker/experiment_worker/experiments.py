"""Single-shot experiment job: claim, run every condition, store trials, artifact and summary."""

import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from demo_rag.experiments import experiment_inputs, submit_experiment
from demo_rag.fixtures import DEFAULT_ROOT, FixtureError
from evidence_store.artifacts import ArtifactError, put_bytes
from experiment_engine.alignment import ExperimentError
from experiment_engine.manifest import Encoder, Manifest
from experiment_engine.runner import CancelledError, PatchAdapter, Prompts, run_trials
from experiment_engine.summary import summarize
from instrumentation.plan import N_LAYERS
from run_registry import experiments
from sqlalchemy import Engine

from experiment_worker.worker import DEFAULT_TIMEOUT_SECONDS, WorkResult


def run_experiment_once(
    engine: Engine,
    artifact_root: Path,
    adapter_factory: Callable[[], PatchAdapter],
    *,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    fixture_root: Path = DEFAULT_ROOT,
) -> WorkResult:
    with engine.begin() as conn:
        experiments.recover_stale(conn)
        claimed = experiments.claim_next(conn)
    if claimed is None:
        return WorkResult(None, "idle")
    record, attempt = claimed

    def end(status: str, code: str) -> WorkResult:
        with engine.begin() as conn:
            experiments.finish(conn, record.id, attempt.id, status, error_type=code)
        return WorkResult(record.id, status, code)

    def should_cancel() -> bool:
        with engine.connect() as conn:
            return experiments.cancel_requested(conn, record.id)

    try:
        manifest = Manifest.model_validate_json(record.manifest_json)
        inputs = experiment_inputs(manifest.case_id, manifest.question_variant, fixture_root)
        prompts = Prompts(
            inputs.clean_prompt,
            inputs.corrupt_prompt,
            inputs.clean_cap,
            inputs.stale_cap,
            inputs.fixture_manifest_sha256,
        )
        try:
            adapter = adapter_factory()
        except (OSError, ImportError):  # missing download, no network, or no neural group
            return end("failed", "MODEL_ASSET_UNAVAILABLE")
        outcome = run_trials(
            manifest,
            prompts,
            adapter,
            should_cancel=should_cancel,
            timeout_seconds=timeout_seconds,
        )
        summary = summarize(outcome.trials)
        result = {
            "manifest_sha256": record.manifest_sha256,
            "alignment": outcome.alignment,
            "trials": [{**asdict(t), "metric": t.metric} for t in outcome.trials],
            "summary": summary,
        }
        with engine.begin() as conn:
            artifact_id = put_bytes(
                conn,
                artifact_root,
                json.dumps(result, sort_keys=True).encode("utf-8"),
                mime_type="application/json",
                category="derived",
            )
            if experiments.cancel_requested(conn, record.id):
                raise CancelledError
            experiments.finish(
                conn,
                record.id,
                attempt.id,
                "completed",
                alignment=outcome.alignment,
                summary=summary,
                result_artifact_id=artifact_id,
                trials=outcome.trials,
            )
    except CancelledError:
        return end("cancelled", "CANCELLED")
    except (ExperimentError, ArtifactError, FixtureError) as err:
        return end("failed", err.code)
    except MemoryError:
        return end("blocked_resource", "OUT_OF_MEMORY")
    except Exception:
        end("failed", "INTERNAL_ERROR")
        raise
    return WorkResult(record.id, "completed")


def sweep(
    engine: Engine,
    encode: Encoder,
    *,
    case_id: str,
    sites: list[str],
    question_variant: int = 0,
    repeats: int = 5,
) -> list[tuple[str, bool]]:
    """One experiment per layer and site; returns ``(experiment_id, newly_queued)`` for each."""
    submitted = []
    for site in sites:
        for layer in range(N_LAYERS):
            record, created = submit_experiment(
                engine,
                encode,
                case_id=case_id,
                layer=layer,
                site=site,
                question_variant=question_variant,
                repeats=repeats,
            )
            submitted.append((record.id, created))
    return submitted
