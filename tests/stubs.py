"""Torch-free stand-ins shared by several test modules."""

import hashlib
from collections.abc import Callable
from typing import Any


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
