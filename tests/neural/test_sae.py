"""TopK SAE maths on a tiny hand-built SAE (no download). Run with `uv run pytest -m neural`."""

import pytest

torch = pytest.importorskip("torch")
from feature_analysis.sae import TopKSAE  # noqa: E402

pytestmark = pytest.mark.neural


def _tiny() -> TopKSAE:
    # 3 features over 2 dimensions: e0, e1 and -e0. Decoder rows equal encoder rows.
    weights = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    return TopKSAE(0, weights, torch.zeros(3), weights, torch.tensor([1.0, 1.0]), k=2)


def test_top_k_is_ordered_and_relative_to_the_decoder_bias() -> None:
    encoding = _tiny().encode_vector(torch.tensor([4.0, 3.0]))  # centred: (3, 2)
    assert encoding.features == ((0, 3.0), (1, 2.0))
    assert encoding.recon_l2_error == pytest.approx(0.0, abs=1e-6)
    assert encoding.relative_error == pytest.approx(0.0, abs=1e-6)


def test_inactive_features_are_not_reported_and_error_is_measured() -> None:
    encoding = _tiny().encode_vector(torch.tensor([-1.0, 1.0]))  # centred: (-2, 0)
    assert encoding.features == ((2, 2.0),)
    assert encoding.input_l2_norm == pytest.approx(2**0.5)


def test_encoding_is_identical_when_repeated() -> None:
    sae = _tiny()
    x = torch.tensor([0.5, -2.0])
    assert sae.encode_vector(x) == sae.encode_vector(x)
