"""Activation patching on the real model. Run with `uv run pytest -m neural`."""

import pytest

torch = pytest.importorskip("torch")
from demo_rag.experiments import experiment_inputs  # noqa: E402
from experiment_engine.alignment import align, resolve_site  # noqa: E402
from experiment_engine.manifest import EXCLUDED_CASES  # noqa: E402
from instrumentation.pythia import PythiaAdapter  # noqa: E402

pytestmark = pytest.mark.neural
LAYER = 2


@pytest.fixture(scope="module")
def adapter() -> PythiaAdapter:
    return PythiaAdapter()


def test_sham_patch_is_identical_and_a_clean_patch_changes_the_logits(
    adapter: PythiaAdapter,
) -> None:
    inputs = experiment_inputs("case_0007")
    clean, stale = adapter.tokenize(inputs.clean_prompt), adapter.tokenize(inputs.corrupt_prompt)
    clean_pos, stale_pos = resolve_site(align(clean, stale), "first_divergent")
    _, clean_residuals = adapter.layer_outputs(clean, {LAYER})
    logits, stale_residuals = adapter.layer_outputs(stale, {LAYER})

    sham = adapter.patched_logits(stale, LAYER, stale_pos, stale_residuals[LAYER][stale_pos])
    patched = adapter.patched_logits(stale, LAYER, stale_pos, clean_residuals[LAYER][clean_pos])

    assert torch.equal(sham, logits[-1])
    assert (patched - logits[-1]).abs().max().item() > 1e-4
    # The hook is removed afterwards: an unpatched pass is unchanged.
    assert torch.equal(adapter.logits(stale)[-1], logits[-1])


def test_patching_the_last_layer_at_the_final_token_restores_the_clean_logits(
    adapter: PythiaAdapter,
) -> None:
    """A property of the model's structure, recorded in the protocol: not a finding."""
    inputs = experiment_inputs("case_0007")
    clean, stale = adapter.tokenize(inputs.clean_prompt), adapter.tokenize(inputs.corrupt_prompt)
    clean_logits, residuals = adapter.layer_outputs(clean, {5})
    patched = adapter.patched_logits(stale, 5, len(stale) - 1, residuals[5][-1])
    torch.testing.assert_close(patched, clean_logits[-1], rtol=1e-5, atol=1e-5)


def test_excluded_case_list_matches_the_tokenizer(adapter: PythiaAdapter) -> None:
    multi = []
    for n in range(1, 11):
        inputs = experiment_inputs(f"case_{n:04d}")
        caps = (inputs.clean_cap, inputs.stale_cap)
        if any(len(adapter.tokenize(f" {cap}")) != 1 for cap in caps):
            multi.append(inputs.case_id)
    assert tuple(multi) == EXCLUDED_CASES
