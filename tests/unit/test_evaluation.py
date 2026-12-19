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
