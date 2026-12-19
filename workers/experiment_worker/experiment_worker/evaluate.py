"""Run the frozen evaluation protocol (research-protocols/evaluation_v1.md) on a fresh database.

Everything is generated here from the fixtures: runs, captures, sweeps. The results file lists the
raw rows next to the tables computed from them, and is hashed.
"""

import hashlib
import json
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean, median
from typing import Any

from demo_rag.backends import Backend
from demo_rag.experiments import ground_truth
from demo_rag.fixtures import DEFAULT_ROOT, QUESTION_VARIANTS
from demo_rag.pipeline import run_case
from evaluation.diagnosis import RunFacts
from evaluation.metrics import CaptureRow, ExperimentRow, rq1, rq2, rq3
from evidence_store.engine import make_engine, upgrade_database
from experiment_engine.alignment import ExperimentError
from experiment_engine.manifest import EXCLUDED_CASES, Encoder, Manifest
from feature_analysis.release import FeatureAdapter
from instrumentation.plan import build_plan
from instrumentation.resources import peak_rss_mb
from reporting.report import code_commit
from run_registry import captures, features, queries
from run_registry import experiments as experiment_registry
from sqlalchemy import Engine, text
from trace_ingest.exporter import make_tracer_provider
from trace_ingest.timing import INGEST

from experiment_worker.drain import Model, drain
from experiment_worker.experiments import sweep

DEVELOPMENT_CASES = ("case_0007",)
SITES = ("first_divergent", "suffix:1")
HOOK = "blocks.3.hook_resid_post"
REPEATS = 5
_PROTOCOL = "docs/research-protocols/evaluation_v1.md"
_REPO = Path(__file__).resolve().parents[3]


def split_cases(split: str, fixture_root: Path = DEFAULT_ROOT) -> list[str]:
    everything = sorted(p.stem for p in (fixture_root / "cases").glob("case_*.json"))
    if split == "development":
        return list(DEVELOPMENT_CASES)
    if split == "held_out":
        return [c for c in everything if c not in DEVELOPMENT_CASES]
    raise ValueError(f"unknown split {split!r}")


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(int(q * len(ordered)), len(ordered) - 1)]


def _stats(values: list[float]) -> dict[str, float]:
    return {"mean": fmean(values), "median": median(values), "p95": _percentile(values, 0.95)}


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _protocol_commit() -> str:
    import subprocess

    try:
        return (
            subprocess.run(  # noqa: S603 - fixed arguments
                ["git", "log", "-1", "--format=%H", "--", _PROTOCOL],  # noqa: S607
                cwd=_REPO,
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            ).stdout.strip()
            or "unknown"
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _fixture_reference(runs: int = 10) -> dict[str, float]:
    """Cost of the pipeline without a model: the Rust gate's denominator."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
        url = f"sqlite:///{Path(scratch) / 'fixture.db'}"
        upgrade_database(url)
        engine = make_engine(url)
        tracer = make_tracer_provider(engine).get_tracer("evaluation")
        walls, ingests = [], []
        for _ in range(runs):
            before = INGEST.total
            start = time.perf_counter()
            run_case(engine, tracer, Path(scratch) / "a", "case_0007", "stale_version")
            walls.append(time.perf_counter() - start)
            ingests.append(INGEST.total - before)
        engine.dispose()
    return {
        "runs": runs,
        "wall_mean_s": fmean(walls),
        "ingest_mean_s": fmean(ingests),
        "ingest_share": fmean(ingests) / fmean(walls),
    }


def _run_all(
    engine: Engine, root: Path, backend: Backend, cases: list[str], fixture_root: Path
) -> list[dict[str, Any]]:
    tracer = make_tracer_provider(engine).get_tracer("evaluation")
    made = []
    for case in cases:
        for variant in QUESTION_VARIANTS:
            for fault in ("none", "stale_version"):
                before, start = INGEST.total, time.perf_counter()
                result = run_case(
                    engine,
                    tracer,
                    root,
                    case,
                    fault,
                    capture_content=True,
                    question_variant=variant,
                    backend=backend,
                    fixture_root=fixture_root,
                )
                made.append(
                    {
                        "run_id": result.run_id,
                        "case_id": case,
                        "variant": variant,
                        "fault": fault,
                        "status": result.status,
                        "wall_s": time.perf_counter() - start,
                        "ingest_s": INGEST.total - before,
                    }
                )
    return made


def _queue_captures(engine: Engine, runs: list[dict[str, Any]]) -> None:
    for run in runs:
        with engine.begin() as conn:
            invocation = queries.get_run(conn, run["run_id"])
            assert invocation is not None  # noqa: S101 - created a moment ago
            inv_id = invocation.invocations[0].id
            sequences = captures.token_sequences(conn, inv_id)
            n_prompt = sequences["prompt"].n_tokens
            plan = build_plan(
                [HOOK],
                [n_prompt - 1],  # the final prompt token
                include_logits=False,
                n_tokens=n_prompt + sequences["output"].n_tokens,
                sae=True,
            )
            captures.create_job(
                conn, invocation_id=inv_id, plan_json=plan.canonical_json(), plan_sha256=plan.sha256
            )


def _queue_experiments(engine: Engine, encode: Encoder, cases: list[str]) -> list[dict[str, str]]:
    excluded = []
    for case in cases:
        for variant in QUESTION_VARIANTS:
            try:
                sweep(
                    engine,
                    encode,
                    case_id=case,
                    sites=list(SITES),
                    question_variant=variant,
                    repeats=REPEATS,
                )
            except ExperimentError as err:
                excluded.append({"case_id": case, "variant": str(variant), "reason": err.code})
                break  # the cap is the same for every wording
    return excluded


def _experiment_rows(engine: Engine) -> list[ExperimentRow]:
    rows = []
    with engine.connect() as conn:
        for record in experiment_registry.list_experiments(conn):
            manifest = Manifest.model_validate_json(record.manifest_json)
            attempt = experiment_registry.attempts(conn, record.id)[-1]
            s = attempt.summary
            seconds = None
            if attempt.started_at and attempt.ended_at:
                seconds = (
                    datetime.fromisoformat(attempt.ended_at)
                    - datetime.fromisoformat(attempt.started_at)
                ).total_seconds()
            rows.append(
                ExperimentRow(
                    case_id=manifest.case_id,
                    question_variant=manifest.question_variant,
                    layer=manifest.intervention.layer,
                    site=manifest.intervention.site,
                    status=attempt.status,
                    delta_patch=s["delta_patch"] if s else None,
                    random_mean=s["random_site"]["mean"] if s else None,
                    sham_max=s["sham_delta_max_abs"] if s else None,
                    controls_passed=s["controls_passed"] if s else None,
                    m_clean=s["m_clean"] if s else None,
                    m_corrupt=s["m_corrupt"] if s else None,
                    seconds=seconds,
                )
            )
    return rows


def _facts_and_captures(
    engine: Engine, runs: list[dict[str, Any]], experiments: list[ExperimentRow]
) -> tuple[list[RunFacts], list[CaptureRow], list[float]]:
    neural = {
        (e.case_id, e.question_variant): e.delta_patch
        for e in experiments
        if e.layer == 0 and e.site == "first_divergent" and e.status == "completed"
    }
    matches: dict[tuple[str, int, str], bool] = {}
    superseded: dict[str, bool] = {}
    capture_rows: list[CaptureRow] = []
    capture_seconds: list[float] = []
    with engine.connect() as conn:
        for run in runs:
            record = queries.get_run(conn, run["run_id"])
            assert record is not None  # noqa: S101 - created by this evaluation
            expected = _sha(ground_truth(run["case_id"], run["variant"]).expected_answer)
            invocation = record.invocations[0]
            matches[(run["case_id"], run["variant"], run["fault"])] = (
                invocation.output_sha256 == expected
            )
            superseded[run["run_id"]] = record.retrievals[0].document.valid_to is not None
            for measurement in captures.list_measurements(conn, invocation.id):
                encoding = features.get_encoding(conn, measurement.id)
                if encoding:
                    capture_rows.append(
                        CaptureRow(
                            run["case_id"],
                            run["variant"],
                            run["fault"],
                            tuple(f for f, _ in encoding.features),
                        )
                    )
            for job in captures.jobs_for(conn, invocation.id):
                if job.replay:
                    capture_seconds.append(job.replay["seconds"])
    facts = [
        RunFacts(
            case_id=r["case_id"],
            question_variant=r["variant"],
            fault=r["fault"],
            document_superseded=superseded[r["run_id"]],
            answer_matches=matches[(r["case_id"], r["variant"], r["fault"])],
            paired_answer_matches=matches[(r["case_id"], r["variant"], "none")],
            neural_delta=neural.get((r["case_id"], r["variant"])),
        )
        for r in runs
    ]
    return facts, capture_rows, capture_seconds


def evaluate(
    engine: Engine,
    artifact_root: Path,
    model_factory: Callable[[], Model],
    backend: Backend,
    sae_factory: Callable[[int], FeatureAdapter],
    encode: Encoder,
    split: str,
    *,
    microbench: Callable[[], dict[str, float]] | None = None,
    fixture_root: Path = DEFAULT_ROOT,
) -> dict[str, Any]:
    cases = split_cases(split, fixture_root)
    reference = _fixture_reference()
    started = time.perf_counter()
    runs = _run_all(engine, artifact_root, backend, cases, fixture_root)
    _queue_captures(engine, [r for r in runs if r["status"] == "completed"])
    eligible = [c for c in cases if c not in EXCLUDED_CASES]
    excluded = _queue_experiments(engine, encode, eligible)
    excluded += [
        {"case_id": c, "variant": "all", "reason": "METRIC_TOKENS_INVALID"}
        for c in cases
        if c in EXCLUDED_CASES
    ]
    queued = time.perf_counter()
    jobs = drain(engine, artifact_root, model_factory, sae_factory=sae_factory)
    drained = time.perf_counter()

    experiment_rows = _experiment_rows(engine)
    facts, capture_rows, capture_seconds = _facts_and_captures(engine, runs, experiment_rows)
    wall = [r["wall_s"] for r in runs]
    ingest = [r["ingest_s"] for r in runs]
    experiment_seconds = [e.seconds for e in experiment_rows if e.seconds is not None]
    with engine.connect() as conn:
        failed_jobs = conn.execute(
            text(
                "SELECT 'capture' AS kind, id, status, error_type FROM capture_jobs"
                " WHERE status != 'completed' UNION ALL SELECT 'experiment', id, status, NULL"
                " FROM experiments WHERE status != 'completed'"
            )
        ).all()
    results: dict[str, Any] = {
        "split": split,
        "cases": cases,
        "excluded_from_experiments": excluded,
        "protocol_file": _PROTOCOL,
        "protocol_commit": _protocol_commit(),
        "code_commit": code_commit(),
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "rows": {
            "runs": [
                {k: r[k] for k in ("run_id", "case_id", "variant", "fault", "status")}
                | {"facts": vars(f)}
                for r, f in zip(runs, facts, strict=True)
            ],
            "experiments": [vars(e) for e in experiment_rows],
            "captures": [vars(c) for c in capture_rows],
        },
        "rq1": rq1(facts),
        "rq2": rq2(experiment_rows),
        "rq3": rq3(capture_rows, experiment_rows),
        "rq4": {
            "run_wall_s": _stats(wall),
            "run_ingest_s": _stats(ingest),
            "ingest_share_of_pythia_run": fmean(ingest) / fmean(wall),
            "fixture_reference": reference,
            "capture_job_s": _stats(capture_seconds) if capture_seconds else None,
            "experiment_s": _stats(experiment_seconds) if experiment_seconds else None,
            "queueing_s": queued - started,
            "drain_s": drained - queued,
            "jobs": dict(Counter(jobs)),
            "peak_rss_mb": peak_rss_mb(),
            "microbenchmark": microbench() if microbench else None,
            "gpu_memory": "not measured (no GPU)",
        },
        "failures": [
            dict(zip(("kind", "id", "status", "error_type"), r, strict=True)) for r in failed_jobs
        ],
    }
    return results


def finalize(results: dict[str, Any], database: Path, artifacts: Path) -> dict[str, Any]:
    """Add disk use and the self-hash. Call last: any change afterwards breaks the hash."""
    size = sum(p.stat().st_size for p in artifacts.rglob("*") if p.is_file())
    results["rq4"]["disk_bytes"] = {"database": database.stat().st_size, "artifacts": size}
    body = json.dumps(results, sort_keys=True, separators=(",", ":"), default=str)
    results["results_sha256"] = hashlib.sha256(body.encode("utf-8")).hexdigest()
    return results


def verify(results: dict[str, Any]) -> bool:
    rest = {k: v for k, v in results.items() if k != "results_sha256"}
    body = json.dumps(rest, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(body.encode("utf-8")).hexdigest() == results.get("results_sha256")
