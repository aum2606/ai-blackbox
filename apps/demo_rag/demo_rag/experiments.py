"""The fixture side of an experiment: the two prompts and the two caps for one case."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from demo_rag import model
from demo_rag.fixtures import DEFAULT_ROOT, MANIFEST_NAME, load_case
from demo_rag.model import render_prompt
from demo_rag.retriever import retrieve


@dataclass(frozen=True)
class ExperimentInputs:
    case_id: str
    question_variant: int
    fixture_manifest_sha256: str
    clean_prompt: str  # current document
    corrupt_prompt: str  # superseded document
    clean_cap: str  # e.g. "800"
    stale_cap: str


def experiment_inputs(
    case_id: str, question_variant: int = 0, root: Path = DEFAULT_ROOT
) -> ExperimentInputs:
    case = load_case(case_id, root, question_variant=question_variant)
    current, stale = retrieve(case, "none"), retrieve(case, "stale_version")
    return ExperimentInputs(
        case_id=case_id,
        question_variant=question_variant,
        fixture_manifest_sha256=hashlib.sha256((root / MANIFEST_NAME).read_bytes()).hexdigest(),
        clean_prompt=render_prompt(current.text, case.question),
        corrupt_prompt=render_prompt(stale.text, case.question),
        clean_cap=case.expected_answer.split()[0],
        stale_cap=model.generate(stale.text).split()[0],
    )
