"""The whole evaluation pipeline against stubs: runs, captures, sweeps, tables, hash."""

from pathlib import Path

from demo_rag.backends import Backend
from experiment_worker.evaluate import evaluate, finalize, split_cases, verify
from sqlalchemy import Engine
from stubs import StubBoth, StubModel, StubSAE


def test_splits_keep_development_out_of_held_out() -> None:
    development, held_out = split_cases("development"), split_cases("held_out")
    assert development == ["case_0007"]
    assert len(held_out) == 9 and "case_0007" not in held_out and "case_0010" in held_out


def test_development_split_produces_tables_costs_and_a_verifiable_hash(
    engine: Engine, artifact_root: Path, stub_backend: Backend, tmp_path: Path
) -> None:
    results = evaluate(
        engine,
        artifact_root,
        StubBoth,
        stub_backend,
        StubSAE,
        StubModel().tokenize,
        "development",
        microbench=lambda: {"unhooked_forward_ms": 1.0},
    )
    runs = results["rows"]["runs"]
    assert len(runs) == 6 and {r["fault"] for r in runs} == {"none", "stale_version"}
    assert len(results["rows"]["experiments"]) == 36  # 3 wordings x 6 layers x 2 sites
    assert len(results["rows"]["captures"]) == 6
    assert results["rq4"]["jobs"] == {"completed": 6 + 36} and results["failures"] == []

    diagnosers = results["rq1"]["diagnosers"]
    assert (
        diagnosers["trace_only"]["accuracy"] == 1.0 and diagnosers["integrated"]["accuracy"] == 1.0
    )
    assert results["rq1"]["n_cases"] == 1
    assert {cell["site"] for cell in results["rq2"]} == {"first_divergent", "suffix:1"}
    assert results["rq3"]["feature_overlap"]["none"]["mean"] == 1.0  # the stub SAE never varies
    assert results["rq4"]["fixture_reference"]["runs"] == 10
    assert results["rq4"]["microbenchmark"] == {"unhooked_forward_ms": 1.0}

    (tmp_path / "blackbox.db").write_bytes(b"db")
    final = finalize(results, tmp_path / "blackbox.db", artifact_root)
    assert verify(final)
    final["rq1"]["n_runs"] = 999
    assert not verify(final)  # an edited results file is detected
