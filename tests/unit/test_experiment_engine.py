import pytest
from demo_rag.experiments import experiment_inputs
from experiment_engine.alignment import (
    ExperimentError,
    align,
    control_sites,
    resolve_site,
)
from experiment_engine.manifest import Manifest, resolve_manifest
from experiment_engine.summary import Trial, summarize

# clean and stale differ at index 3 and the stale prompt is one token longer
CLEAN = [1, 2, 3, 40, 5, 6, 7]
STALE = [1, 2, 3, 50, 51, 5, 6, 7]


def _word_encoder(text: str) -> list[int]:
    """One token per word; a cap like '800' is one token, so it can stand in for the tokenizer."""
    vocabulary: dict[str, int] = {}
    return [abs(hash(word)) % 10**8 for word in text.split()] or [vocabulary.get(text, 0)]


def test_align_and_resolve_sites() -> None:
    alignment = align(CLEAN, STALE)
    assert (alignment.prefix, alignment.suffix) == (3, 3)
    assert resolve_site(alignment, "first_divergent") == (3, 3)
    assert resolve_site(alignment, "prefix:0") == (0, 0)
    assert resolve_site(alignment, "suffix:1") == (6, 7)  # final token of each
    assert resolve_site(alignment, "suffix:3") == (4, 5)


@pytest.mark.parametrize(
    "site", ["prefix:3", "suffix:0", "suffix:4", "first_divergent:1", "middle", "prefix:x", ""]
)
def test_unaligned_sites_are_refused(site: str) -> None:
    with pytest.raises(ExperimentError) as err:
        resolve_site(align(CLEAN, STALE), site)
    assert err.value.code == "ALIGNMENT_AMBIGUOUS"


def test_identical_prompts_have_no_divergent_site() -> None:
    with pytest.raises(ExperimentError):
        resolve_site(align(CLEAN, CLEAN), "first_divergent")


def test_controls_are_other_suffix_positions_only() -> None:
    alignment = align(CLEAN, STALE)
    assert control_sites(alignment, (6, 7)) == [(5, 6), (4, 5)]
    assert (0, 0) not in control_sites(alignment, (3, 3))  # no prefix positions


def _manifest(case_id: str = "case_0007", **changes: object) -> Manifest:
    inputs = experiment_inputs(case_id)
    kwargs: dict[str, object] = {
        "case_id": case_id,
        "question_variant": 0,
        "fixture_manifest_sha256": inputs.fixture_manifest_sha256,
        "clean_prompt": inputs.clean_prompt,
        "corrupt_prompt": inputs.corrupt_prompt,
        "clean_cap": inputs.clean_cap,
        "stale_cap": inputs.stale_cap,
        "layer": 3,
        "site": "first_divergent",
        "repeats": 5,
        "base_seed": 42,
        "encode": _word_encoder,
    }
    kwargs.update(changes)
    return resolve_manifest(**kwargs)[0]  # type: ignore[arg-type]


def test_experiment_inputs_come_from_the_two_document_versions() -> None:
    inputs = experiment_inputs("case_0007")
    assert (inputs.clean_cap, inputs.stale_cap) == ("800", "500")
    assert "800 units" in inputs.clean_prompt and "500 units" in inputs.corrupt_prompt


def test_manifest_hash_is_stable_and_sensitive_to_every_choice() -> None:
    assert _manifest().sha256 == _manifest().sha256
    assert _manifest(layer=4).sha256 != _manifest().sha256
    assert _manifest(base_seed=1).sha256 != _manifest().sha256
    assert Manifest.model_validate_json(_manifest().canonical_json()) == _manifest()


def test_multi_token_caps_are_excluded_by_rule() -> None:
    def two_token_caps(text: str) -> list[int]:
        return [1, 2] if text.strip().isdecimal() else _word_encoder(text)

    with pytest.raises(ExperimentError) as err:
        _manifest(encode=two_token_caps)
    assert err.value.code == "METRIC_TOKENS_INVALID"


def test_unsupported_layer_is_refused() -> None:
    with pytest.raises(ExperimentError) as err:
        _manifest(layer=6)
    assert err.value.code == "HOOK_UNSUPPORTED"


def _trials(patch: float, sham: float, clean: float = 3.0, corrupt: float = 1.0) -> list[Trial]:
    values = {
        "clean": clean, "corrupt": corrupt, "patch": patch, "sham": sham, "random_site": corrupt
    }  # fmt: skip
    return [Trial(c, r, v, 0.0) for r in (0, 1) for c, v in values.items()]


def test_summary_reports_raw_effect_recovery_and_controls() -> None:
    summary = summarize(_trials(patch=2.0, sham=1.0))
    assert summary["delta_patch"] == 1.0 and summary["recovery"] == 0.5
    assert summary["controls_passed"] is True and summary["control_failures"] == []
    assert summary["random_site"]["mean"] == 0.0 and summary["repeats"] == 2


def test_recovery_is_withheld_when_the_gap_is_too_small() -> None:
    summary = summarize(_trials(patch=1.05, sham=1.0, clean=1.05, corrupt=1.0))
    assert summary["recovery"] is None and "below" in summary["recovery_reason"]
    assert summary["delta_patch"] == pytest.approx(0.05)  # the raw effect is still reported


def test_a_failed_sham_is_reported_not_dropped() -> None:
    summary = summarize(_trials(patch=2.0, sham=1.2))
    assert summary["controls_passed"] is False
    assert "sham" in summary["control_failures"][0]
    assert summary["delta_patch"] == 1.0
