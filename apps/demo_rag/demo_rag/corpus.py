"""The fixed prompt corpus used to label features: every case, document version and wording."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from demo_rag.fixtures import DEFAULT_ROOT, QUESTION_VARIANTS, load_case
from demo_rag.model import render_prompt


@dataclass(frozen=True)
class CorpusPrompt:
    case_id: str
    question_variant: int
    document_version: int
    prompt: str


def corpus_prompts(root: Path = DEFAULT_ROOT) -> tuple[CorpusPrompt, ...]:
    case_ids = sorted(p.stem for p in (root / "cases").glob("case_*.json"))
    prompts = []
    for case_id in case_ids:
        for variant in QUESTION_VARIANTS:
            case = load_case(case_id, root, question_variant=variant)
            prompts += [
                CorpusPrompt(case_id, variant, d.version, render_prompt(d.text, case.question))
                for d in case.documents
            ]
    return tuple(prompts)


def corpus_sha256(prompts: tuple[CorpusPrompt, ...]) -> str:
    """Ties a label to the exact text it was derived from."""
    digest = hashlib.sha256()
    for item in prompts:
        digest.update(
            (
                f"{item.case_id}|{item.question_variant}|{item.document_version}|{item.prompt}\x00"
            ).encode()
        )
    return digest.hexdigest()
