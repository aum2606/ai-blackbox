"""Run every queued job with one model load (an evaluation queues hundreds)."""

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from experiment_engine.runner import PatchAdapter
from feature_analysis.release import FeatureAdapter
from instrumentation.plan import CaptureAdapter
from sqlalchemy import Engine

from experiment_worker.experiments import run_experiment_once
from experiment_worker.worker import DEFAULT_TIMEOUT_SECONDS, run_once


class Model(CaptureAdapter, PatchAdapter, Protocol):
    """One object serving both capture and patching, as PythiaAdapter does."""


def drain(
    engine: Engine,
    artifact_root: Path,
    model_factory: Callable[[], Model],
    *,
    sae_factory: Callable[[int], FeatureAdapter] | None = None,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    max_jobs: int = 10_000,
) -> Counter[str]:
    """Captures first, then experiments, until nothing is queued. Returns counts by status."""
    loaded: list[Model] = []
    saes: dict[int, FeatureAdapter] = {}

    def model() -> Model:  # loaded on first use, then shared
        if not loaded:
            loaded.append(model_factory())
        return loaded[0]

    def sae(layer: int) -> FeatureAdapter:
        if sae_factory is None:
            raise OSError("no SAE source")
        if layer not in saes:
            saes[layer] = sae_factory(layer)
        return saes[layer]

    done: Counter[str] = Counter()
    for _ in range(max_jobs):
        result = run_once(
            engine, artifact_root, model, timeout_seconds=timeout_seconds, sae_factory=sae
        )
        if result.job_id is None:
            result = run_experiment_once(
                engine, artifact_root, model, timeout_seconds=timeout_seconds
            )
        if result.job_id is None:
            return done
        done[result.status] += 1
    raise RuntimeError(f"stopped after {max_jobs} jobs; the queue may be refilling")
