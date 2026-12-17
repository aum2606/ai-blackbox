"""Re-run what a report claims, on an empty database, and compare value by value (ADR-014).

Changed inputs (report, fixtures, model or SAE revision, manifest) are refusals, not warnings.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from demo_rag.experiments import case_manifest, ground_truth
from experiment_engine.manifest import Encoder
from experiment_engine.runner import PatchAdapter
from feature_analysis.release import SAE_REVISION, FeatureAdapter
from instrumentation.plan import MODEL_REVISION, CaptureAdapter, CapturePlan
from reporting.report import ExperimentEntry, InvocationEntry, Report
from run_registry import experiments
from sqlalchemy import Engine

from experiment_worker.experiments import run_experiment_once


class ReproduceError(Exception):
    """The report cannot be reproduced as published; ``code`` says why."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Check:
    name: str
    reported: float | str
    reproduced: float | str
    ok: bool


@dataclass(frozen=True)
class Models:
    """The model-backed pieces, injectable so tests run without torch."""

    patch: Callable[[], PatchAdapter]
    capture: Callable[[], CaptureAdapter]
    sae: Callable[[int], FeatureAdapter]
    encode: Encoder


def _close(name: str, reported: float, reproduced: float, tolerance: float) -> Check:
    return Check(name, reported, reproduced, abs(reported - reproduced) <= tolerance)


def _verify_inputs(report: Report) -> None:
    if report.report_sha256 != report.computed_sha256():
        raise ReproduceError("REPORT_TAMPERED", "the report does not match its own hash")
    truth = ground_truth(report.run.case_id, report.run.question_variant)
    if truth.fixture_manifest_sha256 != report.fixture_manifest_sha256:
        raise ReproduceError("FIXTURES_CHANGED", "the fixtures differ from the report's")
    revisions = [e.manifest.model.revision for e in report.experiments]
    revisions += [i.model_revision for i in report.invocations if i.neural_access == "available"]
    if any(r != MODEL_REVISION for r in revisions) or report.sae_revision != SAE_REVISION:
        raise ReproduceError("REVISION_MISMATCH", "model or SAE revision differs from the report")


def _experiment(
    report: Report,
    entry: ExperimentEntry,
    engine: Engine,
    artifact_root: Path,
    models: Models,
) -> list[Check]:
    manifest = entry.manifest
    resolved = case_manifest(
        models.encode,
        case_id=manifest.case_id,
        layer=manifest.intervention.layer,
        site=manifest.intervention.site,
        question_variant=manifest.question_variant,
        repeats=manifest.repeats,
        base_seed=manifest.seed_policy.base_seed,
    )
    if resolved.sha256 != entry.manifest_sha256 or manifest.sha256 != entry.manifest_sha256:
        raise ReproduceError(
            "MANIFEST_MISMATCH", f"{entry.experiment_id} no longer resolves to its hash"
        )
    with engine.begin() as conn:
        record, _ = experiments.submit(
            conn,
            manifest_json=manifest.canonical_json(),
            manifest_sha256=entry.manifest_sha256,
            protocol_version=manifest.protocol_version,
        )
    run_experiment_once(engine, artifact_root, models.patch)
    with engine.connect() as conn:
        attempt = experiments.attempts(conn, record.id)[-1]
    name = f"layer {manifest.intervention.layer} {manifest.intervention.site}"
    if attempt.summary is None or entry.summary is None:
        return [Check(f"{name}: status", entry.status, attempt.status, False)]
    old, new, tolerance = entry.summary, attempt.summary, report.tolerances
    checks = [
        _close(f"{name}: delta_patch", old["delta_patch"], new["delta_patch"],
               tolerance["delta_patch"]),
        _close(f"{name}: sham max", old["sham_delta_max_abs"], new["sham_delta_max_abs"],
               tolerance["sham_delta_max_abs"]),
    ]  # fmt: skip
    pairs = zip(old["random_site"]["values"], new["random_site"]["values"], strict=True)
    checks += [
        _close(f"{name}: random site {i}", a, b, tolerance["random_site"])
        for i, (a, b) in enumerate(pairs)
    ]
    return checks


def _captures(report: Report, invocation: InvocationEntry, models: Models) -> list[Check]:
    measured = [m for m in report.measurements if m.invocation_id == invocation.id]
    if not measured:
        return []
    if invocation.token_ids is None:
        return [Check(f"invocation {invocation.id}: token IDs", "needed", "not in report", False)]
    plan = CapturePlan(
        hooks=tuple(sorted({m.hook_name for m in measured if m.kind == "activation"})),
        positions=tuple(sorted({m.token_position for m in measured})),
        include_logits=any(m.kind == "logits" for m in measured),
    )
    ids = invocation.token_ids.prompt + invocation.token_ids.output
    data = models.capture().capture(ids, plan)
    again = {(c.kind, c.hook_name, c.token_position): c for c in data.measurements}
    tolerance = report.tolerances
    checks: list[Check] = []
    for m in measured:
        name = f"{m.hook_name} position {m.token_position} {m.kind}"
        captured = again.get((m.kind, m.hook_name, m.token_position))
        if captured is None:
            checks.append(Check(f"{name}: captured", "yes", "no", False))
            continue
        checks.append(
            _close(f"{name}: L2 norm", m.summary["l2_norm"], captured.summary["l2_norm"],
                   tolerance["activation_l2_norm"])
        )  # fmt: skip
        if m.sae is None:
            continue
        encoding = models.sae(m.sae.layer).encode_payload(captured.payload)
        old_ids = ",".join(str(f) for f, _ in m.sae.features)
        new_ids = ",".join(str(f) for f, _ in encoding.features)
        checks.append(Check(f"{name}: feature IDs", old_ids, new_ids, old_ids == new_ids))
        if old_ids == new_ids:
            worst = max(
                (abs(a - b) for (_, a), (_, b) in
                 zip(m.sae.features, encoding.features, strict=True)),
                default=0.0,
            )  # fmt: skip
            checks.append(
                Check(f"{name}: largest feature value change", 0.0, worst,
                      worst <= tolerance["feature_value"])
            )  # fmt: skip
    return checks


def reproduce(report: Report, engine: Engine, artifact_root: Path, models: Models) -> list[Check]:
    """``engine`` should be empty; non-completed experiments are not reproduction targets."""
    _verify_inputs(report)
    checks: list[Check] = []
    for entry in report.experiments:
        if entry.status == "completed":
            checks += _experiment(report, entry, engine, artifact_root, models)
    for invocation in report.invocations:
        checks += _captures(report, invocation, models)
    return checks
