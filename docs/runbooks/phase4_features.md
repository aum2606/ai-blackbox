# Runbook: Phase 4 (SAE feature exploration)

Builds on the [Phase 3 runbook](phase3_neural.md): the `neural` group, a real-model run with content capture, and the capture worker. Decisions are in [ADR-012](../adr/adr-012.md).

## Setup

```bash
uv sync --group neural
uv run alembic upgrade head
uv run python scripts/compat_sae.py
```

The first use downloads layer 3 of `EleutherAI/sae-pythia-70m-deduped-32k` at the pinned commit (about 134 MB) into the Hugging Face cache. Other layers download only if you capture them. The repository states no licence, so the weights stay in your local cache: never commit or redistribute them.

The gate writes [the report](../compatibility/sae-pythia-70m-deduped-32k.md). It checks that layer 3 reconstruction error (FVU) is under 0.3, that feeding layer 2 or layer 4 activations is at least 1.5x worse, and that repeated encodings are bit-identical.

## Capture with features

Create a run as in Phase 3, then add `"sae": true` to the capture request. Negative positions count from the end of prompt plus output; with 4 generated tokens, `-5` is the final prompt token, the one position that can be compared across runs.

```bash
curl -X POST localhost:8000/v1/invocations/<invocation_id>/captures -H "content-type: application/json" -d '{"hooks": ["blocks.3.hook_resid_post"], "token_positions": [-5], "sae": true}'
uv run python -m experiment_worker
```

## Candidate labels

```bash
uv run python -m experiment_worker annotate --layer 3
```

This runs all 60 fixture prompts (10 cases x 2 document versions x 3 question wordings) and keeps, for each feature, the 5 contexts where it was strongest (position 0 is skipped). The label lists the most common tokens there. Labels are `inferred` and `unverified`, record the prompt corpus hash, and point to the exact case, wording, document version and position. Running it again on the same corpus changes nothing.

## Compare two runs

Create one run with `--fault none` and one with `--fault stale_version` (or another `--question-variant`), capture the final prompt token at the same layer in both, then open one run page and paste the other run's ID under **Compare with another run**. Or call:

```bash
curl "localhost:8000/v1/feature-comparisons?a=<measurement_a>&b=<measurement_b>"
```

| Error code | Meaning |
|---|---|
| `ENCODING_NOT_FOUND` (404) | The capture did not ask for `sae` |
| `ALIGNMENT_AMBIGUOUS` (422) | Different SAE layers, or a position other than the final prompt token |
| `MODEL_ASSET_UNAVAILABLE` | On a job: the model or SAE could not be loaded |

## Checks

```bash
uv run pytest            # no torch needed
uv run pytest -m neural  # model and SAE cached; about a minute and a half
```

## Limitations

- A label is a guess from 60 short, similar prompts. Many features get labels like `":"` because punctuation and template words dominate this corpus. Read the contexts, not just the word.
- The stored "relative error" is per activation and measured against the SAE's decoder bias; it is not the batch FVU in the gate report.
- Differences between two runs are measurements, not causes. Causal claims need the Phase 5 controlled experiments.
- Only residual-stream SAEs are supported. Attention and MLP SAEs are not used.
- Position 0 has a very large norm (an attention-sink effect seen in Phase 3) and is left out of labels.
- A compared pair must use the same layer and SAE release.
