"""Versioned experiment manifests: fully resolved and hashed before anything runs (ADD §6.2)."""

import hashlib
import json
from collections.abc import Callable
from typing import Literal

from instrumentation.plan import MODEL_ID, MODEL_REVISION, N_LAYERS
from pydantic import BaseModel, ConfigDict, Field, field_validator

from experiment_engine.alignment import (
    Alignment,
    ExperimentError,
    align,
    control_sites,
    resolve_site,
)

PROTOCOL_VERSION = "0.1.0"
# Caps that are not one pythia token (protocol §Phase 5); a neural test checks this list.
EXCLUDED_CASES = ("case_0008", "case_0010")
CONTROLS = ("clean_baseline", "corrupt_baseline", "sham_patch", "random_site_patch")
Encoder = Callable[[str], list[int]]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelRef(_Strict):
    model_id: str
    revision: str


class Intervention(_Strict):
    type: Literal["activation_patch"] = "activation_patch"
    source: Literal["clean"] = "clean"
    target: Literal["corrupt"] = "corrupt"
    layer: int = Field(ge=0, lt=N_LAYERS)
    site: str


class Metric(_Strict):
    type: Literal["target_logit_difference"] = "target_logit_difference"
    position: Literal["final_prompt_token"] = "final_prompt_token"
    target_token_id: int  # current cap
    alternative_token_id: int  # stale cap


class SeedPolicy(_Strict):
    base_seed: int
    increment_per_repeat: bool = True


class Manifest(_Strict):
    protocol_version: str
    case_id: str
    question_variant: int
    fixture_manifest_sha256: str
    clean_prompt_sha256: str
    corrupt_prompt_sha256: str
    model: ModelRef
    intervention: Intervention
    metric: Metric
    controls: tuple[str, ...]
    repeats: int = Field(ge=1, le=20)
    seed_policy: SeedPolicy
    exclusion_rule: Literal["single_token_caps_only"] = "single_token_caps_only"

    @field_validator("protocol_version")
    @classmethod
    def _supported(cls, value: str) -> str:
        parts = value.split(".")
        if len(parts) != 3 or parts[:2] != ["0", "1"] or not parts[2].isdecimal():
            raise ValueError(f"unsupported protocol version {value!r}")
        return value

    def canonical_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cap_token(encode: Encoder, cap: str) -> int:
    ids = encode(f" {cap}")
    if len(ids) != 1:
        raise ExperimentError(
            "METRIC_TOKENS_INVALID", f"cap {cap!r} is {len(ids)} tokens, not one (excluded by rule)"
        )
    return ids[0]


def resolve_manifest(
    *,
    case_id: str,
    question_variant: int,
    fixture_manifest_sha256: str,
    clean_prompt: str,
    corrupt_prompt: str,
    clean_cap: str,
    stale_cap: str,
    layer: int,
    site: str,
    repeats: int,
    base_seed: int,
    encode: Encoder,
) -> tuple[Manifest, Alignment]:
    """Check everything that can be checked without running the model, then freeze it."""
    if not 0 <= layer < N_LAYERS:
        raise ExperimentError("HOOK_UNSUPPORTED", f"layer {layer} is not supported")
    metric = Metric(
        target_token_id=cap_token(encode, clean_cap),
        alternative_token_id=cap_token(encode, stale_cap),
    )
    alignment = align(encode(clean_prompt), encode(corrupt_prompt))
    control_sites(alignment, resolve_site(alignment, site))  # refuses an unusable site early
    manifest = Manifest(
        protocol_version=PROTOCOL_VERSION,
        case_id=case_id,
        question_variant=question_variant,
        fixture_manifest_sha256=fixture_manifest_sha256,
        clean_prompt_sha256=sha256_text(clean_prompt),
        corrupt_prompt_sha256=sha256_text(corrupt_prompt),
        model=ModelRef(model_id=MODEL_ID, revision=MODEL_REVISION),
        intervention=Intervention(layer=layer, site=site),
        metric=metric,
        controls=CONTROLS,
        repeats=repeats,
        seed_policy=SeedPolicy(base_seed=base_seed),
    )
    return manifest, alignment
