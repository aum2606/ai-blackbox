"""The one supported SAE release and the torch-free types around it (ADR-012)."""

from dataclasses import dataclass
from typing import Protocol

SAE_RELEASE = "EleutherAI/sae-pythia-70m-deduped-32k"
SAE_REVISION = "7a64bade597212176dfe0782f9d839b94f0addaf"
SAE_K = 16
SAE_LATENTS = 32768
SUPPORTED_LAYERS = tuple(range(6))  # layer N output, the same tensor as blocks.N.hook_resid_post


@dataclass(frozen=True)
class FeatureEncoding:
    """Top-k features of one activation, with how well the SAE rebuilt it. All are measurements."""

    features: tuple[tuple[int, float], ...]  # (feature_id, value), largest first
    # ||x - x_hat||^2 / ||x - b_dec||^2. A per-vector stand-in for FVU: b_dec is the SAE's learned
    # centre, because one vector has no variance of its own. The gate reports true batch FVU.
    relative_error: float
    recon_l2_error: float
    input_l2_norm: float


class FeatureAdapter(Protocol):
    layer: int

    def encode_payload(self, payload: bytes) -> FeatureEncoding:
        """``payload`` is a safetensors activation produced by the capture adapter."""
        ...
