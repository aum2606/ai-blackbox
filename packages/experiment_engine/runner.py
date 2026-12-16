"""Run the conditions of one experiment against a patch-capable model. No torch import here."""

import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from experiment_engine.alignment import ExperimentError, align, control_sites, resolve_site
from experiment_engine.manifest import Manifest, cap_token, sha256_text
from experiment_engine.summary import Trial


class CancelledError(Exception):
    pass


class PatchAdapter(Protocol):
    """Logits are indexable by token ID, residuals by position; torch tensors and lists both fit."""

    def tokenize(self, prompt: str) -> list[int]: ...

    def layer_outputs(self, token_ids: list[int], layers: set[int]) -> tuple[Any, dict[int, Any]]:
        """Logits for every position, and each layer's residual output per position."""
        ...

    def patched_logits(self, token_ids: list[int], layer: int, position: int, vector: Any) -> Any:
        """Final-position logits with one residual replaced."""
        ...


@dataclass(frozen=True)
class Prompts:
    clean_prompt: str
    corrupt_prompt: str
    clean_cap: str
    stale_cap: str
    fixture_manifest_sha256: str


@dataclass(frozen=True)
class Outcome:
    trials: list[Trial]
    alignment: dict[str, Any]


def _verify(manifest: Manifest, prompts: Prompts, adapter: PatchAdapter) -> None:
    """The stored manifest must still describe what is about to run."""
    checks = {
        "fixtures": prompts.fixture_manifest_sha256 == manifest.fixture_manifest_sha256,
        "clean prompt": sha256_text(prompts.clean_prompt) == manifest.clean_prompt_sha256,
        "stale prompt": sha256_text(prompts.corrupt_prompt) == manifest.corrupt_prompt_sha256,
        "metric tokens": (
            cap_token(adapter.tokenize, prompts.clean_cap),
            cap_token(adapter.tokenize, prompts.stale_cap),
        )
        == (manifest.metric.target_token_id, manifest.metric.alternative_token_id),
    }
    changed = [name for name, same in checks.items() if not same]
    if changed:
        raise ExperimentError("MANIFEST_MISMATCH", f"changed since submission: {changed}")


def run_trials(
    manifest: Manifest,
    prompts: Prompts,
    adapter: PatchAdapter,
    *,
    should_cancel: Callable[[], bool],
    timeout_seconds: float,
) -> Outcome:
    _verify(manifest, prompts, adapter)
    clean_ids = adapter.tokenize(prompts.clean_prompt)
    corrupt_ids = adapter.tokenize(prompts.corrupt_prompt)
    alignment = align(clean_ids, corrupt_ids)
    layer = manifest.intervention.layer
    target = resolve_site(alignment, manifest.intervention.site)
    controls = control_sites(alignment, target)
    target_id, alternative_id = (
        manifest.metric.target_token_id,
        manifest.metric.alternative_token_id,
    )

    trials: list[Trial] = []
    control_positions: list[list[int]] = []
    deadline = time.monotonic() + timeout_seconds

    def add(condition: str, repeat: int, logits: Any, site: tuple[int, int] | None) -> None:
        trials.append(
            Trial(
                condition=condition,
                repeat=repeat,
                target_logit=float(logits[target_id]),
                alternative_logit=float(logits[alternative_id]),
                layer=None if site is None else layer,
                clean_position=None if site is None else site[0],
                corrupt_position=None if site is None else site[1],
            )
        )

    for repeat in range(manifest.repeats):
        if should_cancel():  # between repeats, so no partial write
            raise CancelledError
        if time.monotonic() > deadline:
            raise ExperimentError("JOB_TIMEOUT", "the experiment exceeded its time budget")
        step = repeat if manifest.seed_policy.increment_per_repeat else 0
        control = random.Random(manifest.seed_policy.base_seed + step).choice(controls)  # noqa: S311
        control_positions.append(list(control))
        clean_logits, clean_residuals = adapter.layer_outputs(clean_ids, {layer})
        stale_logits, stale_residuals = adapter.layer_outputs(corrupt_ids, {layer})
        clean_vectors, stale_vectors = clean_residuals[layer], stale_residuals[layer]
        add("clean", repeat, clean_logits[-1], None)
        add("corrupt", repeat, stale_logits[-1], None)
        patch = adapter.patched_logits(corrupt_ids, layer, target[1], clean_vectors[target[0]])
        add("patch", repeat, patch, target)
        sham = adapter.patched_logits(corrupt_ids, layer, target[1], stale_vectors[target[1]])
        add("sham", repeat, sham, target)
        other = adapter.patched_logits(corrupt_ids, layer, control[1], clean_vectors[control[0]])
        add("random_site", repeat, other, control)

    return Outcome(
        trials=trials,
        alignment={
            "prefix": alignment.prefix,
            "suffix": alignment.suffix,
            "clean_length": alignment.clean_length,
            "corrupt_length": alignment.corrupt_length,
            "clean_position": target[0],
            "corrupt_position": target[1],
            "control_positions_by_repeat": control_positions,
        },
    )
