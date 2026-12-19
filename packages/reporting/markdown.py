"""Human-readable rendering of a Report. Everything comes from the report; nothing is added."""

from reporting.report import MeasurementEntry, Report

_CLASS_TITLES = {
    "observed": "Observed (what the system saw)",
    "measured": "Measured (numbers read from the model)",
    "inferred": "Inferred (interpretations, not verified)",
    "intervened": "Intervened (results of controlled changes)",
}


def _escape(value: str) -> str:
    """Notes are user text: keep them on one line and unable to add HTML, links or table cells."""
    for old, new in (("\\", "\\\\"), ("<", "&lt;"), ("[", "\\["), ("|", "\\|"), ("`", "\\`")):
        value = value.replace(old, new)
    return " ".join(value.split())


def _status(m: MeasurementEntry) -> str:
    if m.verified:
        return "verified"
    return "purged by retention" if m.purged else "FAILED verification"


def render(report: Report) -> str:
    run = report.run
    lines = [
        f"# Diagnostic report `{report.report_id}`",
        "",
        f"Case `{run.case_id}` · retrieval fault `{run.retrieval_fault}` · question wording"
        f" {run.question_variant} · run `{run.run_id}` ({run.status})",
        "",
        "Each statement below is labelled by the kind of evidence behind it. None is a complete"
        " account of why the model behaved as it did.",
        "",
        "## Findings",
    ]
    for evidence_class, title in _CLASS_TITLES.items():
        chosen = [
            f
            for f in report.findings
            if f.evidence_class == evidence_class and f.template != "note"
        ]
        if not chosen:
            continue
        lines += ["", f"### {title}", ""]
        for finding in chosen:
            links = ", ".join(f"{e.type} `{e.id}`" for e in finding.evidence)
            lines.append(f"- {_escape(finding.claim)}")
            lines += [f"  - Caveat: {_escape(c)}" for c in finding.caveats]
            lines.append(f"  - Evidence: {links}")
    researcher = [f for f in report.findings if f.template == "note"]
    if researcher:
        lines += ["", "## Researcher notes (interpretation, not system evidence)", ""]
        lines += [f"- {_escape(f.claim)} (author: {_escape(f.author or '')})" for f in researcher]
    lines += ["", "## Experiments", ""]
    if report.experiments:
        lines += [
            "| Layer | Site | Status | Change in M | Sham max | Random site | Controls |",
            "|---|---|---|---|---|---|---|",
        ]
        for x in report.experiments:
            site = x.manifest.intervention
            s = x.summary
            if x.status == "completed" and s is not None:
                lines.append(
                    f"| {site.layer} | {site.site} | {x.status} | {s['delta_patch']:+.4f} |"
                    f" {s['sham_delta_max_abs']:.2g} | {s['random_site']['mean']:+.4f} |"
                    f" {'passed' if s['controls_passed'] else 'FAILED'} |"
                )
            else:
                lines.append(
                    f"| {site.layer} | {site.site} | {x.status} ({x.error_type}) | | | | |"
                )
    else:
        lines.append("No experiments.")
    lines += ["", "## Missing data", ""]
    lines += [f"- {_escape(item)}" for item in report.missing_data] or ["Nothing is missing."]
    lines += ["", "## Limitations", ""]
    lines += [f"- {_escape(item)}" for item in report.limitations]
    lines += [
        "",
        "## Provenance",
        "",
        f"- Report version {report.report_version}, generated {report.generated_at}",
        f"- Report hash `{report.report_sha256}`",
        f"- Code commit `{report.code_commit}`",
        f"- Fixture manifest `{report.fixture_manifest_sha256}`",
        f"- SAE `{report.sae_release}` at `{report.sae_revision}`",
    ]
    lines += [
        f"- Model `{i.model_id}` revision `{i.model_revision}`, invocation `{i.id}`"
        for i in report.invocations
    ]
    lines += [
        f"- Document `{d.doc_key}` v{d.version}, SHA-256 `{d.sha256}`" for d in report.documents
    ]
    lines += [
        f"- Measurement `{m.id}` ({m.hook_name}, position {m.token_position}), tensor SHA-256"
        f" `{m.artifact_sha256}`, {_status(m)}"
        for m in report.measurements
    ]
    lines += [
        "",
        "## Reproduce",
        "",
        "Save the JSON report and run `uv run python -m experiment_worker reproduce report.json`.",
        "It re-runs the experiments and captures on an empty database and compares each value.",
        "",
    ]
    return "\n".join(lines)
