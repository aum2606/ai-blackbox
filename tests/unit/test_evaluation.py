import pytest
from evaluation.diagnosis import (
    ABSTAIN,
    CORRECT,
    DIAGNOSERS,
    MODEL_ERROR,
    RETRIEVAL_STALE,
    RunFacts,
    confusion,
    diagnose,
    truth,
)
from evaluation.metrics import CaptureRow, ExperimentRow, rq1, rq2, rq3
from evaluation.stats import bootstrap_ci, jaccard, mean_and_pstdev


def facts(fault: str, matches: bool, paired: bool, delta: float | None = 0.2) -> RunFacts:
    return RunFacts("case_0001", 0, fault, fault == "stale_version", matches, paired, delta)


def test_ground_truth_comes_from_the_injected_fault_and_the_answer() -> None:
    assert truth(facts("stale_version", False, False)) == RETRIEVAL_STALE
    assert truth(facts("none", False, False)) == MODEL_ERROR
    assert truth(facts("none", True, True)) == CORRECT


def test_trace_only_and_integrated_agree_and_use_the_document_and_answer() -> None:
    for fault, matches, expected in [
        ("stale_version", False, RETRIEVAL_STALE),
        ("none", False, MODEL_ERROR),
        ("none", True, CORRECT),
    ]:
        f = facts(fault, matches, matches)
        assert diagnose("trace_only", f) == diagnose("integrated", f) == expected


def test_behaviour_only_fails_when_the_model_is_wrong_with_either_document() -> None:
    stale = facts("stale_version", matches=False, paired=False)
    assert diagnose("behaviour_only", stale) == MODEL_ERROR != truth(stale)
    fixed_by_swap = facts("stale_version", matches=False, paired=True)
    assert diagnose("behaviour_only", fixed_by_swap) == RETRIEVAL_STALE


def test_neural_only_sees_neither_document_nor_answer() -> None:
    stale, clean = facts("stale_version", False, False), facts("none", False, False)
    assert diagnose("neural_only", stale) == diagnose("neural_only", clean) == RETRIEVAL_STALE
    assert diagnose("neural_only", facts("none", True, True, delta=0.05)) == MODEL_ERROR
    assert diagnose("neural_only", facts("none", True, True, delta=None)) == ABSTAIN


def test_confusion_counts_abstentions_and_every_diagnoser_is_registered() -> None:
    table = confusion([RETRIEVAL_STALE, MODEL_ERROR], [ABSTAIN, MODEL_ERROR])
    assert table[RETRIEVAL_STALE] == {ABSTAIN: 1} and table[MODEL_ERROR] == {MODEL_ERROR: 1}
    for name in DIAGNOSERS:
        assert diagnose(name, facts("none", True, True)) in {
            CORRECT,
            MODEL_ERROR,
            RETRIEVAL_STALE,
            ABSTAIN,
        }


def test_bootstrap_is_seeded_bounded_and_degenerate_when_constant() -> None:
    groups = [[1.0, 1.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]]
    assert bootstrap_ci(groups) == bootstrap_ci(groups)
    low, high = bootstrap_ci(groups)
    assert 0.0 <= low <= 0.625 <= high <= 1.0
    assert bootstrap_ci([[1.0], [1.0], [1.0]]) == (1.0, 1.0)


def test_jaccard_and_spread() -> None:
    assert jaccard({1, 2, 3}, {2, 3, 4}) == pytest.approx(0.5)
    assert jaccard(set(), set()) == 1.0
    mean, spread = mean_and_pstdev([1.0, 2.0, 3.0])
    assert mean == 2.0 and spread == pytest.approx(0.8164965809)


def _row(
    case: str,
    variant: int,
    layer: int,
    delta: float,
    random: float = 0.0,
    site: str = "first_divergent",
) -> ExperimentRow:
    return ExperimentRow(
        case, variant, layer, site, "completed", delta, random, 0.0, True, 1.0, 0.0, 1.0
    )


def test_rq1_reports_accuracy_confusion_and_a_case_interval() -> None:
    runs = [
        facts(fault, matches=False, paired=False, delta=0.2)
        for _ in range(3)
        for fault in ("none", "stale_version")
    ]
    result = rq1(runs)["diagnosers"]
    assert result["trace_only"]["accuracy"] == result["integrated"]["accuracy"] == 1.0
    assert result["trace_only"]["ci95"] == [1.0, 1.0]
    assert result["behaviour_only"]["accuracy"] == 0.5  # fails every stale run
    assert result["neural_only"]["accuracy"] == 0.5  # identical evidence for both faults
    assert result["neural_only"]["confusion"][MODEL_ERROR] == {RETRIEVAL_STALE: 3}


def test_rq2_averages_wordings_per_case_and_compares_with_the_control() -> None:
    rows = [_row("a", v, 0, 0.2, 0.0) for v in range(3)] + [
        _row("b", v, 0, -0.1, 0.0) for v in range(3)
    ]
    (cell,) = rq2(rows)
    assert cell["n_cases"] == 2 and cell["mean_delta"] == pytest.approx(0.05)
    assert cell["share_patch_above_random"] == 0.5 and cell["sham_failures"] == 0
    assert cell["mean_recovery"] == pytest.approx(0.05)  # gap 1.0 >= 0.1


def test_rq3_overlap_and_spread_across_wordings() -> None:
    captures = [CaptureRow("a", v, "none", (1, 2, 3) if v < 2 else (3, 4, 5)) for v in range(3)]
    rows = [_row("a", v, 0, float(v)) for v in range(3)]
    result = rq3(captures, rows)
    assert result["feature_overlap"]["none"]["n_pairs"] == 3
    assert result["feature_overlap"]["none"]["max"] == 1.0
    assert result["delta_std_across_wordings"][0]["mean_std"] == pytest.approx(0.8164965809)
