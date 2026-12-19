"""RQ1-RQ3 tables from raw run, experiment and capture rows. Pure: no database, no model."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from statistics import fmean
from typing import Any

from evaluation.diagnosis import DIAGNOSERS, RunFacts, confusion, diagnose, truth
from evaluation.stats import bootstrap_ci, jaccard, mean_and_pstdev

RECOVERY_MIN_GAP = 0.1


@dataclass(frozen=True)
class ExperimentRow:
    case_id: str
    question_variant: int
    layer: int
    site: str
    status: str
    delta_patch: float | None
    random_mean: float | None
    sham_max: float | None
    controls_passed: bool | None
    m_clean: float | None
    m_corrupt: float | None
    seconds: float | None


@dataclass(frozen=True)
class CaptureRow:
    case_id: str
    question_variant: int
    fault: str
    features: tuple[int, ...]


def rq1(runs: list[RunFacts]) -> dict[str, Any]:
    """Accuracy per diagnoser with a case-level interval, plus the confusion matrix."""
    truths = [truth(r) for r in runs]
    cases = sorted({r.case_id for r in runs})
    out: dict[str, Any] = {"n_runs": len(runs), "n_cases": len(cases), "diagnosers": {}}
    for name in DIAGNOSERS:
        predictions = [diagnose(name, r) for r in runs]
        right = [float(p == t) for p, t in zip(predictions, truths, strict=True)]
        by_case = [
            [v for v, r in zip(right, runs, strict=True) if r.case_id == case] for case in cases
        ]
        low, high = bootstrap_ci(by_case)
        out["diagnosers"][name] = {
            "accuracy": fmean(right),
            "ci95": [low, high],
            "abstentions": predictions.count("abstain"),
            "confusion": confusion(truths, predictions),
        }
    return out


def rq2(rows: list[ExperimentRow]) -> list[dict[str, Any]]:
    """Per site and layer: the mean change in M over cases, against the random-site control."""
    done = [r for r in rows if r.status == "completed" and r.delta_patch is not None]
    cells: dict[tuple[str, int], dict[str, list[ExperimentRow]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in done:
        cells[(row.site, row.layer)][row.case_id].append(row)
    table = []
    for (site, layer), by_case in sorted(cells.items()):
        deltas = [fmean([r.delta_patch or 0.0 for r in v]) for v in by_case.values()]
        controls = [fmean([r.random_mean or 0.0 for r in v]) for v in by_case.values()]
        recoveries = [
            fmean([(r.delta_patch or 0.0) / ((r.m_clean or 0.0) - (r.m_corrupt or 0.0)) for r in v])
            for v in by_case.values()
            if all(abs((r.m_clean or 0.0) - (r.m_corrupt or 0.0)) >= RECOVERY_MIN_GAP for r in v)
        ]
        low, high = bootstrap_ci([[d] for d in deltas])
        table.append(
            {
                "site": site,
                "layer": layer,
                "n_cases": len(deltas),
                "mean_delta": fmean(deltas),
                "ci95": [low, high],
                "mean_random_site": fmean(controls),
                "share_patch_above_random": fmean(
                    [float(d > c) for d, c in zip(deltas, controls, strict=True)]
                ),
                "mean_recovery": fmean(recoveries) if recoveries else None,
                "n_recovery_defined": len(recoveries),
                "sham_failures": sum(
                    r.controls_passed is False for v in by_case.values() for r in v
                ),
            }
        )
    return table


def rq3(captures: list[CaptureRow], rows: list[ExperimentRow]) -> dict[str, Any]:
    """Stability across the 3 question wordings; no threshold is declared to mean stable."""
    sets: dict[tuple[str, str], dict[int, set[int]]] = defaultdict(dict)
    for c in captures:
        sets[(c.case_id, c.fault)][c.question_variant] = set(c.features)
    overlap: dict[str, list[float]] = defaultdict(list)
    for (_, fault), by_variant in sorted(sets.items()):
        for a, b in combinations(sorted(by_variant), 2):
            overlap[fault].append(jaccard(by_variant[a], by_variant[b]))
    spread: dict[tuple[str, int], list[float]] = defaultdict(list)
    grouped: dict[tuple[str, int, str], list[float]] = defaultdict(list)
    for r in rows:
        if r.status == "completed" and r.delta_patch is not None:
            grouped[(r.site, r.layer, r.case_id)].append(r.delta_patch)
    for (site, layer, _), values in grouped.items():
        if len(values) == 3:
            spread[(site, layer)].append(mean_and_pstdev(values)[1])
    return {
        "feature_overlap": {
            fault: {"mean": fmean(v), "min": min(v), "max": max(v), "n_pairs": len(v)}
            for fault, v in sorted(overlap.items())
        },
        "delta_std_across_wordings": [
            {"site": site, "layer": layer, "mean_std": fmean(v), "n_cases": len(v)}
            for (site, layer), v in sorted(spread.items())
        ],
    }
