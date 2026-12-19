"""Markdown tables from the evaluation results files, so the write-up never hand-copies numbers.

Run: ``uv run python scripts/render_evaluation.py evaluation/v1 docs/evaluation/tables_v1.md``
"""

import contextlib
import json
import sys
from pathlib import Path


def pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def main(folder: str, out: str) -> None:
    with (
        Path(out).open("w", encoding="utf-8", newline="\n") as handle,
        contextlib.redirect_stdout(handle),
    ):
        _render(folder)


def _render(folder: str) -> None:
    for split in ("held_out", "development"):
        d = json.loads((Path(folder) / f"results_{split}.json").read_text(encoding="utf-8"))
        r1, q4 = d["rq1"], d["rq4"]
        print(f"## {split.replace('_', '-')} split\n")
        print(
            f"Results file hash `{d['results_sha256'][:16]}…`, code commit `{d['code_commit'][:12]}`,"
            f" protocol commit `{d['protocol_commit'][:12]}`. {r1['n_runs']} runs over"
            f" {r1['n_cases']} cases; jobs {q4['jobs']}; failures {len(d['failures'])}.\n"
        )
        print("### RQ1: diagnosis\n")
        print("| Diagnoser | Accuracy | 95% interval over cases | Abstentions |\n|---|---|---|---|")
        for name, v in r1["diagnosers"].items():
            low, high = v["ci95"]
            print(
                f"| {name} | {pct(v['accuracy'])} | {pct(low)} to {pct(high)} | {v['abstentions']} |"
            )
        print("\nConfusion (rows: truth; columns: prediction)\n")
        for name, v in r1["diagnosers"].items():
            print(f"- {name}: " + "; ".join(f"{t} → {c}" for t, c in v["confusion"].items() if c))
        print("\n### RQ2: patching specificity (change in M, mean over cases)\n")
        print(
            "| Site | Layer | Cases | Mean change | 95% interval | Random site | Patch above random | Mean recovery | Sham failures |"
        )
        print("|---|---|---|---|---|---|---|---|---|")
        for c in d["rq2"]:
            rec = "n/a" if c["mean_recovery"] is None else f"{c['mean_recovery']:.2f}"
            print(
                f"| {c['site']} | {c['layer']} | {c['n_cases']} | {c['mean_delta']:+.3f} |"
                f" {c['ci95'][0]:+.3f} to {c['ci95'][1]:+.3f} | {c['mean_random_site']:+.4f} |"
                f" {pct(c['share_patch_above_random'])} | {rec} | {c['sham_failures']} |"
            )
        print("\n### RQ3: stability across the 3 question wordings\n")
        for fault, v in d["rq3"]["feature_overlap"].items():
            print(
                f"- Feature overlap (Jaccard of top-16, layer 3), fault `{fault}`: mean {v['mean']:.2f},"
                f" range {v['min']:.2f} to {v['max']:.2f} over {v['n_pairs']} wording pairs"
            )
        spread = ", ".join(
            f"{x['site']} L{x['layer']}: {x['mean_std']:.3f}"
            for x in d["rq3"]["delta_std_across_wordings"]
        )
        print(
            f"- Standard deviation of the change in M across wordings (mean over cases): {spread}"
        )
        print("\n### RQ4: cost\n")
        w, i, f = q4["run_wall_s"], q4["run_ingest_s"], q4["fixture_reference"]
        print(
            f"- Run with pythia: mean {w['mean'] * 1000:.0f} ms, p95 {w['p95'] * 1000:.0f} ms; persisting spans and events"
            f" {i['mean'] * 1000:.1f} ms ({q4['ingest_share_of_pythia_run'] * 100:.1f}% of the run)"
        )
        print(
            f"- Run with the fixture model (no model): {f['wall_mean_s'] * 1000:.1f} ms, of which persistence"
            f" {f['ingest_mean_s'] * 1000:.1f} ms ({f['ingest_share'] * 100:.0f}%)"
        )
        if q4["capture_job_s"]:
            print(
                f"- Capture job (replay + SAE encode): mean {q4['capture_job_s']['mean'] * 1000:.0f} ms"
            )
        if q4["experiment_s"]:
            print(
                f"- Experiment (5 repeats x 5 conditions): mean {q4['experiment_s']['mean']:.2f} s, p95 {q4['experiment_s']['p95']:.2f} s"
            )
        m = q4["microbenchmark"]
        if m:
            print(
                f"- Forward pass: unhooked {m['unhooked_forward_ms']:.1f} ms, with read-only hook"
                f" {m['hooked_forward_ms']:.1f} ms ({m['hook_overhead_pct']:+.1f}%); SAE encode {m['sae_encode_ms']:.1f} ms"
            )
        print(
            f"- Queueing {q4['queueing_s']:.0f} s, job drain {q4['drain_s']:.0f} s; peak memory {q4['peak_rss_mb']:.0f} MB;"
            f" disk: database {q4['disk_bytes']['database'] / 1e6:.1f} MB, artifacts {q4['disk_bytes']['artifacts'] / 1e6:.1f} MB;"
            f" GPU memory: {q4['gpu_memory']}"
        )
        if d["excluded_from_experiments"]:
            print(
                "- Excluded from experiments: "
                + ", ".join(
                    f"{e['case_id']} ({e['reason']})" for e in d["excluded_from_experiments"]
                )
            )
        print()
    api = json.loads((Path(folder) / "api_profile_held_out.json").read_text(encoding="utf-8"))
    print("## API latency (held-out database, in-process, 200 requests each)\n")
    print("| Endpoint | p50 ms | p95 ms | max ms |\n|---|---|---|---|")
    for name, v in api["endpoints"].items():
        print(f"| {name} | {v['p50_ms']:.1f} | {v['p95_ms']:.1f} | {v['max_ms']:.1f} |")
    ing = json.loads((Path(folder) / "ingest_profile.json").read_text(encoding="utf-8"))
    print("\n## Trace persistence against the SQLite floor (Rust gate)\n")
    print(
        f"- Fixture-model run: {ing['fixture_run_wall_ms_median']:.1f} ms median; persistence"
        f" {ing['pipeline_ingest_ms_median']:.1f} ms median (p95 {ing['pipeline_ingest_ms_p95']:.1f} ms),"
        f" {ing['ingest_share_of_fixture_run'] * 100:.0f}% of the run"
    )
    print(
        f"- The same {ing['transactions_per_run']} transactions through raw sqlite3: {ing['raw_sqlite_floor_ms_median']:.1f} ms;"
        f" Python overhead above that floor: {ing['python_overhead_over_floor_ms']:.1f} ms"
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
