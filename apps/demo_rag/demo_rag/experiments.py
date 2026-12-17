"""The fixture side of an experiment: the two prompts and the two caps for one case."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from experiment_engine.manifest import Encoder, Manifest, resolve_manifest
from reporting.evidence import GroundTruth
from run_registry import experiments as registry
from sqlalchemy import Engine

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


def ground_truth(case_id: str, question_variant: int = 0) -> GroundTruth:
    """The fixture truth a run's answer is judged against, kept apart from system output."""
    inputs = experiment_inputs(case_id, question_variant)
    return GroundTruth(
        expected_answer=load_case(case_id).expected_answer,
        stale_answer=f"{inputs.stale_cap} units",
        fixture_manifest_sha256=inputs.fixture_manifest_sha256,
    )


def case_manifest(
    encode: Encoder,
    *,
    case_id: str,
    layer: int,
    site: str,
    question_variant: int = 0,
    repeats: int = 5,
    base_seed: int = 42,
) -> Manifest:
    """Resolve the full manifest for one case, refusing what cannot run."""
    inputs = experiment_inputs(case_id, question_variant)
    manifest, _ = resolve_manifest(
        case_id=case_id,
        question_variant=question_variant,
        fixture_manifest_sha256=inputs.fixture_manifest_sha256,
        clean_prompt=inputs.clean_prompt,
        corrupt_prompt=inputs.corrupt_prompt,
        clean_cap=inputs.clean_cap,
        stale_cap=inputs.stale_cap,
        layer=layer,
        site=site,
        repeats=repeats,
        base_seed=base_seed,
        encode=encode,
    )
    return manifest


def submit_experiment(
    engine: Engine,
    encode: Encoder,
    *,
    case_id: str,
    layer: int,
    site: str,
    question_variant: int = 0,
    repeats: int = 5,
    base_seed: int = 42,
) -> tuple[registry.ExperimentRecord, bool]:
    """Queue the resolved manifest. Used by the API and the CLI sweep."""
    manifest = case_manifest(
        encode,
        case_id=case_id,
        layer=layer,
        site=site,
        question_variant=question_variant,
        repeats=repeats,
        base_seed=base_seed,
    )
    with engine.begin() as conn:
        return registry.submit(
            conn,
            manifest_json=manifest.canonical_json(),
            manifest_sha256=manifest.sha256,
            protocol_version=manifest.protocol_version,
        )
