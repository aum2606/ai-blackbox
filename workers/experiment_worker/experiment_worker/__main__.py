"""Background model work (needs `uv sync --group neural`).

``python -m experiment_worker``                    runs one queued capture, else one experiment
``python -m experiment_worker annotate --layer 3`` builds candidate feature labels for a layer
``python -m experiment_worker sweep --case case_0007`` queues one experiment per layer and site
``python -m experiment_worker reproduce report.json`` re-runs a report on an empty database
``python -m experiment_worker drain``              runs every queued job with one model load
``python -m experiment_worker purge [--dry-run]``   deletes expired raw content (RETENTION_RAW_DAYS)
``python -m experiment_worker evaluate --split held_out`` runs the frozen protocol
``python -m experiment_worker backup DIR`` / ``restore DIR [--force]`` hash-verified copies
"""

import argparse
import functools
import os
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from demo_rag.fixtures import FixtureError
from evidence_store.backup import BackupError, backup, restore
from evidence_store.engine import (
    artifact_root,
    database_url,
    make_engine,
    raw_retention_days,
    upgrade_database,
)
from evidence_store.retention import purge
from experiment_engine.alignment import ExperimentError
from experiment_engine.runner import PatchAdapter
from feature_analysis.release import SUPPORTED_LAYERS, FeatureAdapter
from instrumentation.plan import CaptureAdapter
from pydantic import ValidationError
from reporting.report import Report
from sqlalchemy.engine import make_url

from experiment_worker.annotate import PromptEncoder, annotate
from experiment_worker.drain import Model, drain
from experiment_worker.evaluate import evaluate, finalize
from experiment_worker.experiments import run_experiment_once, sweep
from experiment_worker.reproduce import Models, ReproduceError, reproduce
from experiment_worker.worker import DEFAULT_TIMEOUT_SECONDS, run_once


def _load_model() -> Model:
    from instrumentation.pythia import PythiaAdapter  # imports torch

    return PythiaAdapter()


def _load_patch_adapter() -> PatchAdapter:
    from instrumentation.pythia import PythiaAdapter  # imports torch

    return PythiaAdapter()


def _load_adapter() -> CaptureAdapter:
    from instrumentation.pythia import PythiaAdapter  # imports torch

    return PythiaAdapter()


def _load_sae(layer: int) -> FeatureAdapter:
    from feature_analysis.sae import TopKSAE  # imports torch

    return TopKSAE.from_pretrained(layer)


def load_prompt_encoder(layer: int) -> PromptEncoder:
    from feature_analysis.sae import TopKSAE  # imports torch
    from instrumentation.pythia import PythiaAdapter

    adapter, sae = PythiaAdapter(), TopKSAE.from_pretrained(layer)

    def encode(prompt: str) -> list[tuple[str, list[tuple[int, float]]]]:
        token_ids = adapter.tokenize(prompt)
        _, outputs = adapter.layer_outputs(token_ids, {layer})
        values, indices = sae.encode(outputs[layer])
        return [
            (
                adapter.decode([token]),
                [
                    (int(f), float(v))
                    for v, f in zip(values[i], indices[i], strict=True)
                    if float(v) > 0
                ],
            )
            for i, token in enumerate(token_ids)
        ]

    return encode


def _reproduce_models() -> Models:
    """One pythia instance shared by patching, capture and tokenizing."""
    from instrumentation.pythia import PythiaAdapter  # imports torch

    adapter = functools.lru_cache(maxsize=1)(PythiaAdapter)
    return Models(
        patch=adapter,
        capture=adapter,
        sae=functools.lru_cache(maxsize=None)(_load_sae),
        encode=lambda text: adapter().tokenize(text),
    )


def _run_reproduce(report_path: str, database: str | None) -> None:
    try:
        report = Report.model_validate_json(Path(report_path).read_bytes())
    except (OSError, ValidationError) as err:
        raise SystemExit(f"cannot read the report: {err}") from err
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
        url = database or f"sqlite:///{Path(scratch) / 'reproduce.db'}"
        upgrade_database(url)
        engine = make_engine(url)
        try:
            checks = reproduce(report, engine, Path(scratch) / "artifacts", _reproduce_models())
        except ReproduceError as err:
            raise SystemExit(f"{err.code}: {err}") from err
        finally:
            engine.dispose()
    for check in checks:
        status = "match" if check.ok else "MISMATCH"
        print(f"{status:8} {check.name}: reported {check.reported}, reproduced {check.reproduced}")
    failed = sum(not c.ok for c in checks)
    print(f"{len(checks)} values compared, {failed} mismatched")
    if failed:
        raise SystemExit(1)
    if not checks:
        print("nothing in this report can be re-run (no experiments or captures)")


def _run_evaluation(split: str, out_dir: str, workdir: str | None) -> None:
    import json
    import statistics
    import time

    from demo_rag.pythia_backend import PythiaBackend
    from feature_analysis.sae import TopKSAE
    from sqlalchemy import text

    work = Path(workdir or f".local/evaluation-{split}")
    if work.exists() and any(work.iterdir()):
        raise SystemExit(f"{work} is not empty; delete it to run the evaluation again from scratch")
    work.mkdir(parents=True, exist_ok=True)
    url, root = f"sqlite:///{work / 'blackbox.db'}", work / "artifacts"
    upgrade_database(url)
    engine = make_engine(url)
    backend = PythiaBackend()
    adapter = backend.adapter
    saes: dict[int, TopKSAE] = {}

    def sae(layer: int) -> TopKSAE:
        return saes.setdefault(layer, TopKSAE.from_pretrained(layer))

    def microbench() -> dict[str, float]:
        from demo_rag.corpus import corpus_prompts

        ids = adapter.tokenize(corpus_prompts()[0].prompt)
        vector = adapter.layer_outputs(ids, {3})[1][3][-1]

        def timed(call: Callable[[], object]) -> float:
            start = time.perf_counter()
            call()
            return (time.perf_counter() - start) * 1000

        # Alternate the two passes so drift and warm-up affect both alike; report medians.
        for _ in range(5):
            adapter.logits(ids)
        plain, hooked, encode = [], [], []
        for _ in range(40):
            plain.append(timed(lambda: adapter.logits(ids)))
            hooked.append(timed(lambda: adapter.layer_outputs(ids, {3})))
            encode.append(timed(lambda: sae(3).encode_vector(vector)))
        plain_ms, hooked_ms = statistics.median(plain), statistics.median(hooked)
        return {
            "unhooked_forward_ms": plain_ms,
            "hooked_forward_ms": hooked_ms,
            "hook_overhead_pct": (hooked_ms - plain_ms) / plain_ms * 100,
            "sae_encode_ms": statistics.median(encode),
        }

    results = evaluate(
        engine, root, lambda: adapter, backend, sae, adapter.tokenize, split, microbench=microbench
    )
    with engine.begin() as conn:
        conn.execute(text("PRAGMA wal_checkpoint(TRUNCATE)"))
    engine.dispose()
    final = finalize(results, work / "blackbox.db", root)
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    out = target / f"results_{split}.json"
    out.write_text(
        json.dumps(final, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    print(f"wrote {out} (sha256 {final['results_sha256'][:16]})")
    for name, data in final["rq1"]["diagnosers"].items():
        print(f"  RQ1 {name}: accuracy {data['accuracy']:.3f}, 95% CI {data['ci95']}")
    print(f"  jobs: {final['rq4']['jobs']}, failures: {len(final['failures'])}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="experiment_worker")
    commands = parser.add_subparsers(dest="command")
    labels = commands.add_parser("annotate", help="label SAE features from the fixture prompts")
    labels.add_argument("--layer", type=int, choices=SUPPORTED_LAYERS, required=True)
    grid = commands.add_parser("sweep", help="queue one experiment per layer and patch site")
    grid.add_argument("--case", required=True)
    grid.add_argument("--sites", default="first_divergent,suffix:1", help="comma-separated")
    grid.add_argument("--question-variant", type=int, choices=[0, 1, 2], default=0)
    grid.add_argument("--repeats", type=int, choices=range(1, 21), default=5, metavar="1-20")
    commands.add_parser(
        "drain", help="run every queued capture and experiment, loading the model once"
    )
    purging = commands.add_parser("purge", help="delete expired raw content, with an audit trail")
    purging.add_argument("--dry-run", action="store_true", help="count only; change nothing")
    purging.add_argument("--days", type=int, help="override RETENTION_RAW_DAYS")
    saving = commands.add_parser("backup", help="copy the database and artifacts to a new folder")
    saving.add_argument("directory")
    loading = commands.add_parser("restore", help="verify a backup, then replace the data with it")
    loading.add_argument("directory")
    loading.add_argument(
        "--force", action="store_true", help="replace existing data (kept renamed)"
    )
    ev = commands.add_parser(
        "evaluate", help="run the frozen evaluation protocol on a new database"
    )
    ev.add_argument("--split", choices=["development", "held_out"], required=True)
    ev.add_argument("--out", default="evaluation/v1")
    ev.add_argument("--workdir", help="default .local/evaluation-<split>; must not exist yet")
    again = commands.add_parser("reproduce", help="re-run a JSON report and compare")
    again.add_argument("report")
    again.add_argument("--database", help="an empty database URL (default: a temporary file)")
    args = parser.parse_args()
    if args.command in ("backup", "restore"):
        db_file = Path(make_url(database_url()).database or "")
        try:
            if args.command == "backup":
                copied = backup(db_file, artifact_root(), Path(args.directory))
            else:
                copied = restore(Path(args.directory), db_file, artifact_root(), force=args.force)
        except BackupError as err:
            raise SystemExit(f"{err.code}: {err}") from err
        print(f"{args.command} complete: {copied.artifacts} artifact files, {copied.bytes} bytes")
        return
    if args.command == "purge":
        days = args.days if args.days is not None else raw_retention_days()
        with make_engine(database_url()).begin() as conn:
            done = purge(
                conn, artifact_root(), now=datetime.now(UTC), days=days, dry_run=args.dry_run
            )
        verb = "would delete" if done.dry_run else "deleted"
        print(
            f"{verb} {done.artifacts} artifacts ({done.bytes_freed} bytes) and"
            f" {done.answers} stored answers older than {days} days"
        )
        return
    if args.command == "evaluate":
        _run_evaluation(args.split, args.out, args.workdir)
        return
    if args.command == "reproduce":
        _run_reproduce(args.report, args.database)
        return
    engine = make_engine(database_url())

    if args.command == "drain":
        counts = drain(engine, artifact_root(), _load_model, sae_factory=_load_sae)
        print(
            ", ".join(f"{n} {status}" for status, n in sorted(counts.items())) or "nothing queued"
        )
        return

    if args.command == "sweep":
        adapter = _load_patch_adapter()
        try:
            submitted = sweep(
                engine,
                adapter.tokenize,
                case_id=args.case,
                sites=args.sites.split(","),
                question_variant=args.question_variant,
                repeats=args.repeats,
            )
        except (ExperimentError, FixtureError) as err:
            raise SystemExit(f"{err.code}: {err}") from err
        queued = sum(created for _, created in submitted)
        print(f"queued {queued} experiments, {len(submitted) - queued} already existed")
        print("run `python -m experiment_worker` once per experiment")
        return

    if args.command == "annotate":
        from demo_rag.corpus import corpus_prompts

        count = annotate(engine, corpus_prompts(), load_prompt_encoder(args.layer), args.layer)
        print(f"labelled {count} features at layer {args.layer} (status: unverified)")
        return

    timeout = int(os.environ.get("WORKER_JOB_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS)))
    result = run_once(
        engine,
        artifact_root(),
        _load_adapter,
        timeout_seconds=timeout,
        sae_factory=_load_sae,
    )
    if result.job_id is None:  # no capture waiting: take one experiment
        result = run_experiment_once(
            engine, artifact_root(), _load_patch_adapter, timeout_seconds=timeout
        )
    print(f"job:    {result.job_id or '-'}")
    print(f"status: {result.status}" + (f" ({result.error_type})" if result.error_type else ""))


if __name__ == "__main__":
    main()
