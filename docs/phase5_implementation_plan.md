# Phase 5 Implementation Plan: Causal Experiment Runner

> **Status:** Draft for maintainer review · **Date:** 2026-12-16
> **Governs:** `rules_v1.1.md` (mandatory), ADD v1.1 §2.3, §4.3, §5.5, §6.2, §6.4, §7.6, §8.3, §13 Phase 5; ADR-005, ADR-011.
> **Goal (ADD §13):** Run clean/corrupt/patch/control experiments reproducibly.
> **Exit test (ADD §13):** A known intervention is reproducible, the sham control stays at baseline within the stated tolerance, and failed or negative findings are reported without filtering.

## 1. Decisions (confirmed this session)

| # | Decision | Choice |
|---|---|---|
| D1 | Experiment scope | **One experiment is one patch site**: a layer plus one aligned position, as in the ADD §6.2 manifest. A **sweep helper** in the CLI submits one experiment per layer and site for a case |
| D2 | Notebook export and import | **Later.** pythia-70m runs on the CPU, so it waits until a model too big for the CPU needs it |

Recorded as **ADR-013**, which also records the alignment rule and the metric (§3, §4).

### Facts measured before writing this plan (pythia tokenizer, all 10 cases)

| Fact | Consequence |
|---|---|
| The clean prompt is 2 tokens shorter than the stale one ("Effective" against "Superseded") | Position *N* is not the same thing in both runs, so alignment must be explicit |
| Both prompts share a 6–7 token prefix that ends just before the cap, and a 23–24 token suffix (the question plus `Answer:`) | Prefix and suffix positions align exactly |
| The **first differing token is the cap number** (` 800` against ` 500`) at the same index in both | It is a clean, alignable patch site |
| **Cases 0008 and 0010 have caps that split into two tokens** (` 6`+`70`, ` 9`+`60`) | Under the single-token metric they are **excluded by a rule written before running**. The exclusion is recorded, never hidden |
| pythia's greedy next token after `Answer:` is " The", not a number | The metric compares the logits of the two cap tokens. It does not require the model to "answer correctly" |

## 2. Scope

**In scope (ADD §13 Phase 5)**

1. A versioned experiment manifest, validated and hashed, and stored immutably *before* anything runs.
2. The experiment state machine with attempts, cooperative cancellation, retries that are safe to repeat, and duplicate-submission protection.
3. A token-alignment checker that refuses an ambiguous position.
4. Paired clean and corrupt baselines with a fixed target metric.
5. Activation patching, a sham-patch control and a random-site control, with repeated trials.
6. Every trial stored, plus a result artifact. Summary statistics are computed from the stored trials.
7. Endpoints for results and cancellation, and an experiment page in the dashboard.

**Out of scope**

- Notebook export and import (D2).
- Findings and report export (Phase 6).
- Multi-token answer scoring. Those cases are excluded by rule.
- Patching attention or MLP outputs. Only the residual stream is patched, the same hook points as Phases 3 and 4.
- Any automatic claim that a site "explains" the failure.

## 3. Experiment design (pre-registered in `docs/research-protocols/stale_document_v1.md` §Phase 5)

**Metric (ADD §7.6).** At the final prompt token:

`M = logit(clean cap token) − logit(stale cap token)`

Both token IDs are resolved from the pinned tokenizer and written into the manifest. A case where either cap is not exactly one token is refused with `METRIC_TOKENS_INVALID`.

**Conditions** (ADD §8.3; condition C, "input correction", is identical to A here by construction, so it is listed as such rather than re-run):

| Condition | What runs |
|---|---|
| A: clean baseline | Clean prompt, no patch |
| B: corrupt baseline | Stale prompt, no patch |
| D: activation patch | Stale prompt, with the clean residual at the target site copied in |
| E: sham patch | Stale prompt, with its own residual copied into itself at the same site. Δ must be 0 within 1e-5 |
| F: random-site patch | Stale prompt, with a clean residual copied in at a different aligned suffix position. The same layer is used, and the site is drawn per repeat from `base_seed + repeat` |

**Reported per experiment:**
- `Δ_patch = M(D) − M(B)` is the primary result.
- `Recovery = Δ_patch / (M(A) − M(B))` is given only when `|M(A) − M(B)| ≥ 0.1`. Otherwise it is null, with the reason.
- The sham Δ, and the random-site Δ (mean, min and max over repeats).
- The default is 5 repeats. Patch, sham and baselines are deterministic on CPU, and the repeats confirm that. The random-site sites differ per repeat.

**Control failure is a result, not an error.** If the sham Δ exceeds tolerance, the attempt still completes, and its result carries `controls_passed: false` and the reason. Nothing is filtered or dropped.

## 4. Alignment rule (ADD §5.5)

`align(clean_ids, stale_ids)` computes the common prefix length *p* and the common suffix length *s*. The sites it allows:

- `prefix:i` for any *i* < *p*, at the same index in both prompts.
- `first_divergent`, which is index *p* in both. This is the cap number.
- `suffix:j` for *j* = 1..*s*, the *j*-th token from the end. `suffix:1` is the final prompt token.

Any other position is refused with `ALIGNMENT_AMBIGUOUS`. The resolved positions for both prompts are stored in the attempt.

Random-site controls are drawn from the aligned **suffix** positions, excluding the target site. Prefix residuals are identical in both runs, so a prefix patch would be a no-op (ADR-013).

## 5. Build order (one commit each, no co-author trailer)

| # | Commit | Contents | Acceptance check |
|---|---|---|---|
| 1 | `docs(adr): ADR-013 + protocol` | ADR covering scope, alignment, metric and exclusions. The protocol doc gains a pre-registered Phase 5 section (thresholds, seeds, repeats, the excluded cases and why) | Reviewed before any experiment runs |
| 2 | `feat(store): migration 0005` | New tables `experiments`, `experiment_attempts` and `experiment_trials` (§6) | Up/down and FK tests |
| 3 | `feat(experiments): manifest + alignment` | `packages/experiment_engine/`: a Pydantic manifest with `protocol_version` `0.1.x`, canonical hashing, the alignment rule and metric-token resolution. All pure Python | Unit tests: hash stability, every alignment refusal, exclusion of cases 0008 and 0010 |
| 4 | `feat(instrumentation): patching` | `PythiaAdapter.patched_logits(token_ids, layer, position, vector)`, which replaces one residual vector through a forward hook. `final_logits` for baselines | Neural tests: the sham patch is bit-identical, and a patch changes the metric |
| 5 | `feat(worker): experiment runner` | `python -m experiment_worker` takes one job: captures first, then experiments. It runs the conditions and repeats, checks for cancellation between trials, and writes trials, a result artifact and the summary | Stub-adapter tests: state machine, cancel, retry gives a new attempt, duplicate submission, failure codes |
| 6 | `feat(api): experiments` | `POST /v1/experiments` (validate, dedupe on the manifest hash, re-queue a failed one as a new attempt), `GET /v1/experiments/{id}`, `GET /v1/experiments/{id}/results`, `POST /v1/experiments/{id}/cancel` | Contract tests; OpenAPI snapshot |
| 7 | `feat(worker): sweep helper` | `python -m experiment_worker sweep --case case_0007 --sites first_divergent,suffix:1` submits one experiment per layer and site through the same validation | Test: one experiment per layer and site; resubmitting creates none |
| 8 | `feat(dashboard): experiment page` | `?experiment=<id>`: manifest, status and attempts, a conditions table, an inline-SVG effect chart (patch, sham and random against baseline) and controls passed or failed. A sweep view lists a case's experiments by layer and site | Lint, typecheck, build; browser check |
| 9 | `docs(runbook): phase 5` + exit test | Runbook, README update, and `tests/e2e/test_phase5_exit.py`. Tag `v0.5-causal`; push only when you say so | Fresh-clone run-through |

## 6. Data model (migration `0005_experiments`)

```text
experiments          (id PK, manifest_json, manifest_sha256 UNIQUE, protocol_version,
                      status CHECK(queued|running|completed|failed|blocked_resource|
                                   cancel_requested|cancelled), created_at, updated_at)
experiment_attempts  (id PK, experiment_id FK, attempt_number, status (same set),
                      error_type NULL, alignment_json NULL, summary_json NULL,
                      result_artifact_id FK artifacts NULL, started_at, ended_at,
                      UNIQUE(experiment_id, attempt_number))
experiment_trials    (id PK, attempt_id FK, condition CHECK(clean|corrupt|patch|sham|random_site),
                      repeat, layer NULL, clean_position NULL, corrupt_position NULL,
                      target_logit, alternative_logit, metric)
```

- **Immutability:** a manifest is never edited, and a completed attempt is never changed. A retry is a new attempt under the same experiment.
- **Duplicate submission:** the same manifest hash returns the existing experiment. If that experiment is `failed`, `blocked_resource` or `cancelled`, the submission queues a new attempt. If it is `completed`, the submission returns the existing results.
- **Changing an experiment:** to vary anything, such as the seed, layer or repeats, submit a new manifest, which gets a new hash.
- **Result artifact:** each attempt stores a JSON artifact with every trial and the resolved alignment. The summary is recomputed from the trials and must match.

## 7. Manifest (ADD §6.2, adapted to our fixtures)

```json
{
  "protocol_version": "0.1.0",
  "case_id": "case_0007",
  "question_variant": 0,
  "fixture_manifest_sha256": "…",
  "model": {"model_id": "EleutherAI/pythia-70m-deduped", "revision": "e93a9fa…"},
  "intervention": {"type": "activation_patch", "source": "clean", "target": "corrupt",
                   "layer": 3, "site": "first_divergent"},
  "metric": {"type": "target_logit_difference", "position": "final_prompt_token",
             "target_token_id": 0, "alternative_token_id": 0},
  "controls": ["clean_baseline", "corrupt_baseline", "sham_patch", "random_site_patch"],
  "repeats": 5,
  "seed_policy": {"base_seed": 42, "increment_per_repeat": true},
  "exclusion_rule": "single_token_caps_only"
}
```

The client sends only the case, variant, layer, site and repeats. The server fills in the token IDs, the revisions and the fixture hash, validates the result and stores it. The stored manifest is the full, resolved one, so it can be rerun as it stands.

## 8. Tests

- **Default suite (no torch):**
  - manifest validation and hashing
  - alignment, including every refusal
  - metric-token exclusion
  - state transitions, cancel between trials, retry as a new attempt, duplicate submission
  - summary statistics on known trial values, including recovery being null below the threshold and a sham failure being reported
  - API contracts and the OpenAPI snapshot
  - migration
- **`-m neural`:**
  - a sham patch is bit-identical to the corrupt baseline
  - a patch at `first_divergent` changes M
  - the real worker running one experiment end to end
- **Exit test** (`tests/e2e/test_phase5_exit.py`, neural):
  1. Submit `case_0007`, layer 3, `first_divergent`, 5 repeats, and run the worker.
  2. Check that Δ_patch is identical across repeats and attempts: a retry with the same manifest reproduces it within 1e-6.
  3. Check that the sham Δ stays within 1e-5.
  4. Check that the random-site Δs are reported for every repeat.
  5. Submit `case_0008`, which is refused with `METRIC_TOKENS_INVALID`. The refusal is visible, not skipped.

## 9. Risks

| Risk | Mitigation |
|---|---|
| A tiny model gives tiny or noisy effects | All Δs are reported raw. Recovery is shown only above a denominator threshold. A null or negative result is a valid result |
| Patching a mis-aligned position | The alignment rule refuses anything outside prefix, `first_divergent` or suffix, and the resolved positions are stored per attempt |
| Over-reading a positive Δ as "the cause" | The API and UI say "patching this site changed M by Δ in this setup" (ADD §7.6), always next to the sham and random controls |
| Sweeps over 6 layers × 2 sites × 8 cases take time on CPU | Each experiment is about 25 forward passes of a 70M model, a few seconds. A sweep runs one job per worker call, with no parallel worker |
| Cancel during a write | Cancellation is checked only between trials, and trial rows are written in one transaction at the end of the attempt |
