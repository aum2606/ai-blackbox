"""TopK SAE encoding for the pinned release. Needs the ``neural`` group.

``pre = relu((x - b_dec) @ W_enc.T + b_enc)``; keep the k largest; ``x_hat = f @ W_dec + b_dec``.
"""

import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load, load_file

from feature_analysis.release import (
    SAE_K,
    SAE_LATENTS,
    SAE_RELEASE,
    SAE_REVISION,
    SUPPORTED_LAYERS,
    FeatureEncoding,
)


class TopKSAE:
    def __init__(
        self,
        layer: int,
        encoder: torch.Tensor,
        encoder_bias: torch.Tensor,
        decoder: torch.Tensor,
        decoder_bias: torch.Tensor,
        k: int,
    ) -> None:
        self.layer = layer
        self._encoder, self._encoder_bias = encoder, encoder_bias
        self._decoder, self.decoder_bias = decoder, decoder_bias
        self.k = k

    @classmethod
    def from_pretrained(cls, layer: int) -> "TopKSAE":
        """Download (first use) and load one layer of the pinned release."""
        if layer not in SUPPORTED_LAYERS:
            raise ValueError(f"no SAE for layer {layer}")
        files = {
            name: Path(
                hf_hub_download(SAE_RELEASE, f"layers.{layer}/{name}", revision=SAE_REVISION)
            )
            for name in ("cfg.json", "sae.safetensors")
        }
        config = json.loads(files["cfg.json"].read_text(encoding="utf-8"))
        if (config["k"], config["num_latents"]) != (SAE_K, SAE_LATENTS):
            raise ValueError(f"unexpected SAE config: {config}")
        weights = load_file(files["sae.safetensors"])
        return cls(
            layer,
            weights["encoder.weight"],
            weights["encoder.bias"],
            weights["W_dec"],
            weights["b_dec"],
            config["k"],
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``x`` is [n, d]; returns (values, feature_ids), each [n, k], largest first."""
        with torch.no_grad():
            pre = torch.relu((x - self.decoder_bias) @ self._encoder.T + self._encoder_bias)
            values, indices = torch.topk(pre, self.k, dim=-1)
        return values, indices

    def decode(self, values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            summed = (values.unsqueeze(-1) * self._decoder[indices]).sum(dim=-2)
        return summed + self.decoder_bias

    def encode_vector(self, x: torch.Tensor) -> FeatureEncoding:
        values, indices = self.encode(x.unsqueeze(0))
        x_hat = self.decode(values, indices)[0]
        error = float((x - x_hat).pow(2).sum())
        centred = float((x - self.decoder_bias).pow(2).sum())
        return FeatureEncoding(
            features=tuple(
                (int(i), float(v))
                for v, i in zip(values[0], indices[0], strict=True)
                if float(v) > 0  # a zero in the top-k is an inactive feature, not evidence
            ),
            relative_error=error / centred if centred else 0.0,
            recon_l2_error=error**0.5,
            input_l2_norm=float(x.norm()),
        )

    def encode_payload(self, payload: bytes) -> FeatureEncoding:
        return self.encode_vector(load(payload)["data"])
