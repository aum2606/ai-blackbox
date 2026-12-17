"""Torch-free stand-ins shared by several test modules."""

import hashlib
from collections.abc import Callable
from typing import Any

from feature_analysis.release import FeatureEncoding
from instrumentation.plan import CaptureData, CapturedMeasurement, CapturePlan, hook_layer


def token(word: str) -> int:
    return int(hashlib.sha256(word.encode()).hexdigest()[:7], 16)


class StubModel:
    """One token per word. Patching a clean residual into the cap position moves the metric."""

    def __init__(self, on_forward: Callable[[], None] | None = None) -> None:
        self.on_forward = on_forward

    def tokenize(self, prompt: str) -> list[int]:
        return [token(word) for word in prompt.split()]

    def layer_outputs(self, token_ids: list[int], layers: set[int]) -> tuple[Any, dict[int, Any]]:
        if self.on_forward:
            self.on_forward()
        which = "clean" if token("800") in token_ids else "stale"
        target = 3.0 if which == "clean" else 0.0
        logits = [{token("800"): target, token("500"): 1.0}]
        return logits, {layer: [(which, i) for i in range(len(token_ids))] for layer in layers}

    def patched_logits(self, token_ids: list[int], layer: int, position: int, vector: Any) -> Any:
        which, source = vector
        cap_position = token_ids.index(token("500"))
        helps = which == "clean" and position == cap_position == source
        return {token("800"): 2.0 if helps else 0.0, token("500"): 1.0}


class StubCaptureAdapter:
    """Replays the StubBackend's 5 tokens [1,2,3 | 4,5]; greedy choices match its output."""

    def capture(self, token_ids: list[int], plan: CapturePlan) -> CaptureData:
        return CaptureData(
            measurements=[
                CapturedMeasurement(
                    "activation",
                    hook,
                    hook_layer(hook),
                    position,
                    "float32",
                    [512],
                    f"tensor-{position}".encode(),
                    {"l2_norm": 1.0 + position, "mean": 0.0, "max_abs": 1.0},
                )
                for hook in plan.hooks
                for position in plan.positions
            ],
            argmax_ids=[0, 0, 4, 5, 0],
            max_logit_diff=0.0,
            runtime={"mode": "teacher_forced", "device": "cpu"},
        )


class StubSAE:
    def __init__(self, layer: int) -> None:
        self.layer = layer

    def encode_payload(self, payload: bytes) -> FeatureEncoding:
        return FeatureEncoding(((7, 1.5), (9, 0.5), (11, 0.25)), 0.1, 0.2, 3.0)
