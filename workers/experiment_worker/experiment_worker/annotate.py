"""Build candidate labels for one SAE layer from the fixture prompt corpus."""

from collections.abc import Callable

from demo_rag.corpus import CorpusPrompt, corpus_sha256
from feature_analysis.exemplars import LABELING_METHOD, Context, TopContexts, label_for
from feature_analysis.release import SAE_RELEASE, SAE_REVISION
from run_registry import features
from sqlalchemy import Engine

# prompt -> for each token position: (token text, [(feature_id, value), ...])
PromptEncoder = Callable[[str], list[tuple[str, list[tuple[int, float]]]]]


def annotate(
    engine: Engine, prompts: tuple[CorpusPrompt, ...], encode: PromptEncoder, layer: int
) -> int:
    """Store one label per feature that fired anywhere; returns how many features were labelled."""
    top = TopContexts()
    for item in prompts:
        # Position 0 is skipped: its huge residual norm would dominate every label.
        for position, (token, active) in list(enumerate(encode(item.prompt)))[1:]:
            for feature_id, value in active:
                top.add(
                    feature_id,
                    Context(
                        item.case_id,
                        item.question_variant,
                        item.document_version,
                        position,
                        token,
                        value,
                    ),
                )
    corpus = corpus_sha256(prompts)
    labelled = top.items()
    with engine.begin() as conn:
        for feature_id, contexts in labelled:
            features.upsert_annotation(
                conn,
                sae_release=SAE_RELEASE,
                sae_revision=SAE_REVISION,
                layer=layer,
                feature_id=feature_id,
                label=label_for(contexts),
                labeling_method=LABELING_METHOD,
                evidence=[c.as_evidence() for c in contexts],
                corpus_sha256=corpus,
            )
    return len(labelled)
