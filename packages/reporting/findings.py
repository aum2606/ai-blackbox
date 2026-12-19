"""Findings from fixed templates over stored evidence (ADR-014). No generated prose."""

import hashlib

from experiment_engine.manifest import EXCLUDED_CASES
from trace_schema.ir import EvidenceClass

from reporting.evidence import ExperimentEvidence, MeasurementEvidence, RunEvidence
from reporting.model import EvidenceLink, Finding

REPLAY_CAVEAT = "Replay is teacher-forced and approximate, not exact."
LABEL_CAVEAT = "Labels come from 60 short fixture prompts; they are unverified guesses."
EXPERIMENT_CAVEAT = "Holds for one model, one case and this setup; it is not a general cause."
STALE_PREFERENCE_CAVEAT = (
    "The model prefers the stale cap even with the current document (M is negative), so a positive"
    " change is not a correct answer."
)
TOP_FEATURES = 3


def _link(kind: str, evidence_id: str) -> EvidenceLink:
    return EvidenceLink(type=kind, id=evidence_id)  # type: ignore[arg-type]  # fixed literals


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _retrieval(e: RunEvidence) -> list[Finding]:
    found = []
    for retrieval in e.run.retrievals:
        d = retrieval.document
        state = "the current version" if d.valid_to is None else f"superseded on {d.valid_to}"
        found.append(
            Finding(
                template="retrieval.version",
                evidence_class=EvidenceClass.OBSERVED,
                claim=f"Retrieval returned {d.doc_key} version {d.version}, {state}.",
                evidence=[_link("document", d.id), _link("run", e.run.id)],
            )
        )
    return found


def _answer(e: RunEvidence) -> list[Finding]:
    if not e.run.invocations or not e.run.invocations[0].output_sha256:
        return []
    invocation = e.run.invocations[0]
    truth = e.ground_truth
    expected = f"'{truth.expected_answer}'"
    if invocation.output_sha256 == _sha(truth.expected_answer):
        claim = f"The answer matches the expected {expected}."
    elif invocation.output_sha256 == _sha(truth.stale_answer):
        claim = (
            f"The answer does not match the expected {expected}; it matches the superseded value"
            f" '{truth.stale_answer}'."
        )
    else:
        claim = (
            f"The answer does not match the expected {expected}; it matches neither the current nor"
            " the superseded value."
        )
    return [
        Finding(
            template="answer.correctness",
            evidence_class=EvidenceClass.OBSERVED,
            claim=claim,
            evidence=[_link("run", e.run.id), _link("invocation", invocation.id)],
        )
    ]


def _where(m: MeasurementEvidence) -> str:
    final = " (final prompt token)" if m.final_prompt_token else ""
    return f"position {m.measurement.token_position}{final}"


def _measured(m: MeasurementEvidence) -> list[Finding]:
    measurement = m.measurement
    if measurement.kind != "activation":
        return []
    check = (
        "checksum verified"
        if m.verified
        else "tensor purged by retention"
        if m.purged
        else "checksum FAILED"
    )
    found = [
        Finding(
            template="capture.activation",
            evidence_class=EvidenceClass.MEASURED,
            claim=(
                f"Layer {measurement.layer} residual at token {_where(m)}: L2 norm"
                f" {measurement.summary['l2_norm']:.2f} ({check})."
            ),
            caveats=[REPLAY_CAVEAT],
            evidence=[
                _link("measurement", measurement.id),
                _link("artifact", measurement.artifact_id),
            ],
        )
    ]
    if m.encoding is None:
        return found
    top = m.encoding.features[:TOP_FEATURES]
    listed = ", ".join(f"{feature} ({value:.2f})" for feature, value in top)
    found.append(
        Finding(
            template="features.top",
            evidence_class=EvidenceClass.MEASURED,
            claim=f"SAE layer {m.encoding.layer} strongest features at {_where(m)}: {listed}.",
            caveats=[REPLAY_CAVEAT],
            evidence=[_link("encoding", m.encoding.id), _link("measurement", measurement.id)],
        )
    )
    for feature, _ in top:
        label = m.annotations.get(feature)
        if label:
            found.append(
                Finding(
                    template="features.label",
                    evidence_class=EvidenceClass.INFERRED,
                    claim=(
                        f"Feature {feature} is a candidate for {label.label}"
                        f" ({len(label.evidence)} fixture contexts, {label.status})."
                    ),
                    caveats=[LABEL_CAVEAT],
                    evidence=[_link("annotation", label.id), _link("encoding", m.encoding.id)],
                )
            )
    return found


def _experiment(x: ExperimentEvidence) -> list[Finding]:
    summary = x.attempt.summary
    if x.attempt.status != "completed" or summary is None:
        return []
    site = f"layer {x.manifest.intervention.layer} at {x.manifest.intervention.site}"
    caveats = [EXPERIMENT_CAVEAT]
    if summary["m_clean"] < 0:
        caveats.append(STALE_PREFERENCE_CAVEAT)
    if summary["recovery"] is None:
        caveats.append(f"Recovery is not reported: {summary['recovery_reason']}.")
    evidence = [_link("experiment", x.record.id), _link("attempt", x.attempt.id)]
    if x.attempt.result_artifact_id:
        evidence.append(_link("artifact", x.attempt.result_artifact_id))
    if summary["controls_passed"]:
        template = "experiment.effect"
        claim = (
            f"Patching {site} changed M by {summary['delta_patch']:+.3f} (sham max change"
            f" {summary['sham_delta_max_abs']:.2g}, random site"
            f" {summary['random_site']['mean']:+.3f}, controls passed)."
        )
    else:
        template = "experiment.control_failed"
        claim = (
            f"The sham control moved M by up to {summary['sham_delta_max_abs']:.3g} for {site}:"
            " this effect is not reportable."
        )
    return [
        Finding(
            template=template,
            evidence_class=EvidenceClass.INTERVENED,
            claim=claim,
            caveats=caveats,
            evidence=evidence,
        )
    ]


def derive(e: RunEvidence) -> list[Finding]:
    """Templated findings only; researcher notes are added separately."""
    found = _retrieval(e) + _answer(e)
    for measurement in e.measurements:
        found += _measured(measurement)
    for experiment in e.experiments:
        found += _experiment(experiment)
    return found


def notes(e: RunEvidence) -> list[Finding]:
    return [
        Finding(
            template="note",
            evidence_class=EvidenceClass.INFERRED,
            claim=note.claim,
            caveats=["A researcher's interpretation, not system evidence."],
            evidence=[_link("run", e.run.id)],
            author=note.author,
        )
        for note in e.notes
    ]


def missing_data(e: RunEvidence) -> list[str]:
    """What is *not* available, so that absence is never read as a result."""
    missing = []
    run = e.run
    if not run.capture_content:
        missing.append("No token IDs or text: the run did not opt in to content capture.")
    if run.content_purged:
        missing.append(
            "Raw content of this run was deleted by the retention rule (replay unavailable)."
        )
    if run.status != "completed":
        missing.append(f"The run is {run.status} ({run.error_type}).")
    neural = [i for i in run.invocations if i.neural_access == "available"]
    if run.invocations and not neural:
        missing.append("No neural access (fixture model): no activations, features or replay.")
    elif neural and not e.measurements:
        missing.append("No activations were captured.")
    for job in e.captures:
        if job.status != "completed":
            missing.append(f"Capture {job.id} is {job.status} ({job.error_type}).")
    activations = [m for m in e.measurements if m.measurement.kind == "activation"]
    missing += [
        f"No SAE encoding for measurement {m.measurement.id}."
        for m in activations
        if m.encoding is None
    ]
    if any(m.encoding for m in activations) and not any(m.annotations for m in activations):
        missing.append("No candidate feature labels (the annotate step was not run).")
    if not e.experiments:
        missing.append(f"No experiments for {run.dataset_case_id} wording {run.question_variant}.")
    if run.dataset_case_id in EXCLUDED_CASES:
        missing.append(
            f"{run.dataset_case_id} is excluded from experiments by the single-token cap rule."
        )
    for x in e.experiments:
        if x.attempt.status != "completed":
            missing.append(
                f"Experiment {x.record.id} is {x.attempt.status} ({x.attempt.error_type})."
            )
    return missing
