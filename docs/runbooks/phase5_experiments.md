# Runbook: Phase 5 (causal experiments)

Builds on the [Phase 3 runbook](phase3_neural.md): the `neural` group and the pinned model. Decisions are in [ADR-013](../adr/adr-013.md); the thresholds, seeds and exclusions were written into the [research protocol](../research-protocols/stale_document_v1.md) before anything was run.

## What an experiment does

The same question is asked with the current document (**clean**) and the superseded one (**corrupt**). At one layer and one aligned position, the clean run's internal vector is copied into the corrupt run (**patch**). Two controls run alongside: a **sham** that copies the corrupt run's own vector (must change nothing) and a **random-site** patch from another aligned position.

The metric, at the final prompt token, is `M = logit(current cap) - logit(stale cap)`. The result is `M(patch) - M(corrupt)`.

## Run one

```bash
uv sync --group neural
uv run alembic upgrade head
```

Start the API, then:

```bash
curl -X POST localhost:8000/v1/experiments -H "content-type: application/json" -d '{"case_id": "case_0007", "layer": 3, "site": "first_divergent"}'
uv run python -m experiment_worker
```

`site` is one of `first_divergent` (the cap number), `prefix:<i>` or `suffix:<j>` (`suffix:1` is the final prompt token). Optional: `repeats` (1-20, default 5), `question_variant` (0-2), `base_seed` (default 42).

Open `http://127.0.0.1:5173/?experiment=<id>` with the dashboard running, or call `GET /v1/experiments/{id}/results`.

## Sweep every layer

```bash
uv run python -m experiment_worker sweep --case case_0007 --sites first_divergent,suffix:1
```

This queues one experiment per layer and site (12 here). Run `python -m experiment_worker` once for each; each loads the model, so a full sweep takes a few minutes. View the grid at `?sweep=case_0007`. A site that is refused stops the sweep there; fix it and run the sweep again, which does not duplicate anything.

## Behaviour

- The manifest is resolved, hashed and stored before anything runs, and is never edited. Submitting the same one again returns the original; if it failed or was cancelled, a new attempt is queued and the old one kept.
- `POST /v1/experiments/{id}/cancel` stops a queued experiment at once and a running one between repeats. Nothing partial is stored.
- A failing sham does not fail the attempt: the result says `controls_passed: false` and why.

| Error code | Meaning |
|---|---|
| `METRIC_TOKENS_INVALID` (422) | A cap is not one pythia token. `case_0008` and `case_0010` are excluded by rule |
| `ALIGNMENT_AMBIGUOUS` (422) | The position is not comparable between the two prompts |
| `MODEL_ASSET_UNAVAILABLE` (503, or on a job) | The tokenizer or model could not be loaded |
| `MANIFEST_MISMATCH` | Fixtures, prompts or tokenizer changed since submission |
| `OUT_OF_MEMORY`, `JOB_TIMEOUT`, `WORKER_INTERRUPTED`, `CANCELLED` | Recorded on the attempt |
| `NOT_CANCELLABLE` (409) | The experiment already ended |

## Reading a result

- A change in `M` means "patching this site changed the metric by this much **in this setup**". It is not the cause of the failure, and no other site is ruled out.
- On `case_0007` the model prefers the stale cap even with the current document (`M` is negative in both), so a positive change is not a correct answer.
- Recovery can exceed 100% or be negative: it is a ratio of two small numbers. It is withheld when `|M(clean) - M(corrupt)| < 0.1`. Read the raw change first.
- At the last layer, patching any position but the final one cannot change the output, and patching the final position always restores the clean logits. Both follow from the model's structure.
- One 70M model, one question pattern and a handful of cases: none of this generalises.

## Checks

```bash
uv run pytest            # no torch needed
uv run pytest -m neural  # model cached; about a minute
```

Notebook export and import are not built yet (ADR-013).
