from demo_rag.corpus import corpus_prompts
from experiment_worker.annotate import annotate
from feature_analysis.release import SAE_RELEASE
from run_registry import features
from sqlalchemy import Engine, text


def _encode(prompt: str) -> list[tuple[str, list[tuple[int, float]]]]:
    """Feature 1 fires on every ' units'-like word; feature 2 only at position 0."""
    words = prompt.split(" ")
    return [
        (
            f" {word}",
            ([(2, 99.0)] if i == 0 else []) + ([(1, float(len(word)))] if "units" in word else []),
        )
        for i, word in enumerate(words)
    ]


def test_labels_are_unverified_traceable_and_stable(engine: Engine) -> None:
    prompts = corpus_prompts()
    assert len(prompts) == 60  # 10 cases x 3 question wordings x 2 document versions

    assert annotate(engine, prompts, _encode, layer=3) == 1  # position 0 (feature 2) is skipped
    assert annotate(engine, prompts, _encode, layer=3) == 1
    with engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM feature_annotations")).scalar_one() == 1
        (label,) = features.annotations_for(conn, SAE_RELEASE, 3, [1, 2]).values()

    assert label.status == "unverified" and label.labeling_method == "fixture_max_activation_v1"
    assert label.label.startswith("tokens:") and len(label.evidence) == 5
    by_prompt = {(p.case_id, p.question_variant, p.document_version): p.prompt for p in prompts}
    for context in label.evidence:  # every reference resolves to the text it claims
        prompt = by_prompt[
            (context["case_id"], context["question_variant"], context["document_version"])
        ]
        assert f" {prompt.split(' ')[context['position']]}" == context["token"]
