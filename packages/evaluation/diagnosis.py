"""The four pre-registered diagnosers (protocol evaluation_v1). Each takes only what it may see.

The signatures enforce that: the neural-only function cannot be given a document or an answer.
"""

from collections import Counter
from dataclasses import dataclass

RETRIEVAL_STALE = "retrieval_stale"
MODEL_ERROR = "model_error_with_correct_context"
CORRECT = "correct"
ABSTAIN = "abstain"
LABELS = (RETRIEVAL_STALE, MODEL_ERROR, CORRECT)
NEURAL_THRESHOLD = 0.1  # change in M at layer 0, first_divergent, that counts as "moves toward"


@dataclass(frozen=True)
class RunFacts:
    """Everything known about one run; each diagnoser is handed only its own part."""

    case_id: str
    question_variant: int
    fault: str  # "none" or "stale_version": the injected fault, i.e. the ground truth source
    document_superseded: bool
    answer_matches: bool
    paired_answer_matches: (
        bool  # the no-fault run of the same case and wording (itself if no fault)
    )
    neural_delta: float | None  # layer-0 first_divergent change in M; None if no experiment exists


def truth(facts: RunFacts) -> str:
    if facts.fault == "stale_version":
        return RETRIEVAL_STALE
    return CORRECT if facts.answer_matches else MODEL_ERROR


def trace_only(document_superseded: bool, answer_matches: bool) -> str:
    if document_superseded:
        return RETRIEVAL_STALE
    return CORRECT if answer_matches else MODEL_ERROR


def behaviour_only(answer_matches: bool, paired_answer_matches: bool) -> str:
    if answer_matches:
        return CORRECT
    return RETRIEVAL_STALE if paired_answer_matches else MODEL_ERROR


def neural_only(neural_delta: float | None) -> str:
    if neural_delta is None:
        return ABSTAIN
    return RETRIEVAL_STALE if neural_delta >= NEURAL_THRESHOLD else MODEL_ERROR


def integrated(document_superseded: bool, answer_matches: bool, neural_delta: float | None) -> str:
    """Trace-only always decides, so neural evidence is never consulted (pre-registered no-op)."""
    return trace_only(document_superseded, answer_matches)


def diagnose(name: str, f: RunFacts) -> str:
    if name == "trace_only":
        return trace_only(f.document_superseded, f.answer_matches)
    if name == "behaviour_only":
        return behaviour_only(f.answer_matches, f.paired_answer_matches)
    if name == "neural_only":
        return neural_only(f.neural_delta)
    if name == "integrated":
        return integrated(f.document_superseded, f.answer_matches, f.neural_delta)
    raise ValueError(f"unknown diagnoser {name!r}")


DIAGNOSERS = ("trace_only", "behaviour_only", "neural_only", "integrated")


def confusion(truths: list[str], predictions: list[str]) -> dict[str, dict[str, int]]:
    """``confusion[truth][prediction]`` including abstentions."""
    table: dict[str, Counter[str]] = {label: Counter() for label in LABELS}
    for actual, predicted in zip(truths, predictions, strict=True):
        table[actual][predicted] += 1
    return {actual: dict(counts) for actual, counts in table.items()}
