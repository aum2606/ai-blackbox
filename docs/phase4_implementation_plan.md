# Phase 4 Implementation Plan: SAE Feature Exploration

> **Status:** Draft for maintainer review · **Date:** 2026-12-15
> **Governs:** `rules_v1.1.md` (mandatory), ADD v1.1 §7.5, §9, §13 Phase 4; ADR-005, ADR-006, ADR-011.
> **Goal (ADD §13):** Add candidate feature evidence without pretending to decode reasoning.
> **Exit test (ADD §13):** Repeated encoding is numerically consistent within tolerance, and every feature label can be traced to its source.

## 1. Decisions (confirmed this session)

| # | Decision | Choice |
|---|---|---|
| D1 | SAE | **`EleutherAI/sae-pythia-70m-deduped-32k`** at commit `7a64bade597212176dfe0782f9d839b94f0addaf`. It is a TopK SAE with 32,768 latents and k=16, and `d_in` is 512. Each layer is one safetensors file (134 MB) holding `encoder.weight`, `encoder.bias`, `W_dec` and `b_dec`. Only the layers in use are downloaded: layer 3 first |
| D2 | Labels | **Local exemplars.** For each feature, the system records which fixture tokens activate it most and links to those exact prompts and positions. Labels are `inferred` and `unverified`, using labeling method `fixture_max_activation_v1` |
| D3 | Comparisons | **Clean vs corrupt, plus paraphrases.** A new versioned fixture file adds two paraphrased questions per case. The existing 10 cases are unchanged |

Recorded as **ADR-012**.

### Facts this plan relies on

- **Hook match:** the SAE was trained on Hugging Face layer outputs (`layers.N`). That is the same tensor our hooks read as `blocks.N.hook_resid_post`, and the compatibility gate checks this with numbers instead of assuming it.
- **No license stated:** neither the SAE repo's card nor its metadata states a license. The weights stay in the local Hugging Face cache, are never committed or redistributed, and the ADR records this.
- **No new library:** encoding is our own short function, `top_k(relu(W_enc · (x − b_dec) + b_enc))`. It needs no new dependency, only the existing `neural` group.
- **Download:** about 134 MB for layer 3, which needs your OK. Other layers are optional.

## 2. Scope

**In scope**

1. An SAE compatibility gate with a written report.
2. Encoding of captured activations, storing the top-k features together with reconstruction diagnostics.
3. Candidate labels drawn from local exemplars, with full provenance.
4. Comparison of clean and corrupt runs, and of paraphrases of the same question, at one explicitly aligned token position.
5. API endpoints and a feature-explorer section on the run page, with evidence badges.

**Out of scope**

- Training SAEs, or using any labeling model, which would be paid or remote (ADR-008).
- Neuronpedia or any other remote label source.
- Causal claims, such as "feature X causes the wrong answer". Those need Phase 5 interventions with controls.
- Attention or MLP SAEs. Only the residual stream is used, matching the Phase 3 hooks.

## 3. Compatibility gate (`scripts/compat_sae.py` → `docs/compatibility/sae-pythia-70m-deduped-32k.md`)

| Check | Pass rule |
|---|---|
| Pinned revision, tensor names and shapes | `encoder.weight` [32768, 512], `W_dec` [32768, 512], `cfg.json` k=16, `d_in` 512 |
| Hook match | Mean fraction of variance unexplained (FVU) on layer-3 activations, over all fixture prompts and positions, must be **below 0.3** |
| Negative control | Feeding the layer-3 SAE with layer-2 or layer-4 activations must give a **clearly worse** FVU. This shows the gate can detect a mismatch |
| Determinism | 10 repeated encodings are bit-identical on CPU |
| Resources | Peak RSS and load time are recorded |

If the gate fails, Phase 4 stops and the report says `failed` with the numbers. Nothing is "converted" to make it pass (ADD §7.2).

Two notes on the thresholds:

- The 0.3 FVU threshold is a sanity bound chosen before running, not a quality claim. The measured value is what the report states.
- The first position (an attention-sink position with a very large norm, seen in Phase 3) is reported separately so it cannot distort the mean.

## 4. Build order (one commit each, no co-author trailer)

| # | Commit | Contents | Acceptance check |
|---|---|---|---|
| 1 | `docs(adr): ADR-012 SAE, labels, paraphrases` | Decision, licence note, alternatives, rollback | Reviewed |
| 2 | `feat(fixtures): paraphrase set v1` | `experiments/stale_document/paraphrases_v1.json`: two extra question phrasings per case, listed in the manifest and hash-checked. Loader adds `question_variant` 0–2, where 0 is the original | Fixture tests; the existing cases' hashes are unchanged |
| 3 | `feat(store): migration 0004` | `runs.question_variant`, plus new tables `sae_encodings` and `feature_annotations` (§5) | Up/down and FK tests |
| 4 | `feat(features): TopK SAE adapter + gate` | `packages/feature_analysis/sae.py` loads the pinned layer and runs encode and decode. Pure top-k and FVU helpers are tested without torch. The gate script and report | Gate passes; unit and neural tests |
| 5 | `feat(worker): encode on capture` | The capture plan gains an optional `sae: true`. The worker then encodes each activation and stores `sae_encodings` rows. Without it, Phase 3 behaviour is unchanged | Stub-adapter worker tests; neural end-to-end test |
| 6 | `feat(features): exemplar annotations` | `python -m experiment_worker annotate --layer 3` runs every fixture prompt (all cases × versions × paraphrases) and keeps, for each feature, the top activating token contexts. It writes `feature_annotations`, status `unverified`, with evidence references to case, variant, document version and position | Deterministic re-run gives identical labels; every label has at least one evidence reference |
| 7 | `feat(demo): paraphrase runs` | CLI `--question-variant 0\|1\|2`; `POST /v1/runs` accepts it for the fixture model | Pipeline and contract tests |
| 8 | `feat(api): features and comparisons` | `GET /v1/measurements/{id}/features` returns the top-k features with labels and status. `GET /v1/feature-comparisons?a=&b=` compares two measurements | Contract tests; OpenAPI snapshot refreshed |
| 9 | `feat(dashboard): feature explorer` | Per activation: the top-k features with a `measured` badge, and labels with an `inferred · unverified` badge. Also FVU and SAE provenance, and a compare view between two runs | Lint, typecheck, build; browser check |
| 10 | `docs(runbook): phase 4` | Setup, gate, encoding, annotation, comparison, limitations. Tag `v0.4-features`; push only when you say so | Fresh-clone run-through |

## 5. Data model (migration `0004_features`)

```text
runs.question_variant INTEGER NOT NULL DEFAULT 0          -- 0 = original question
sae_encodings      (id PK, measurement_id FK measurements UNIQUE(measurement_id, sae_release),
                    sae_release, sae_revision, layer, k, features_json  -- [{feature_id, value}] top-k
                    fvu, recon_l2_error, input_l2_norm, created_at)
feature_annotations(id PK, sae_release, sae_revision, layer, feature_id, label,
                    labeling_method, status CHECK(unverified|human_reviewed|experiment_supported),
                    evidence_json, corpus_sha256, created_at,
                    UNIQUE(sae_release, layer, feature_id, labeling_method, corpus_sha256))
```

- **Storage:** top-k is 16 pairs per activation, so it fits in a row and needs no separate artifact. Full dense latents are not stored, and the source activation artifact stays the evidence.
- **Labels are reproducible:** `corpus_sha256` hashes the exact fixture prompts used for labeling, so a label can be tied to the corpus that produced it.
- **Status changes:** the status moves past `unverified` only through an explicit future action. Nothing in Phase 4 promotes it.

## 6. Comparison rule (alignment is explicit)

- **Aligned position:** the two measurements are compared only at the final prompt token, which is the `Answer:` token in every rendered prompt. Clean and stale documents can tokenize to different lengths, so position *N* in one run is not position *N* in the other (ADD §5.5).
- **Refusals:**
  - Two measurements from different SAE releases or layers are refused with `ALIGNMENT_AMBIGUOUS`.
  - Positions other than the final prompt token are refused with `ALIGNMENT_AMBIGUOUS`.
- **Outputs**, all `measured`:
  - top-k overlap (Jaccard)
  - features found only in A, and only in B
  - value differences for shared features
  - FVU for each side
  - labels, attached as `inferred · unverified`
- **Paraphrase stability:** the same Jaccard overlap, between question variants of one case and fault, reported per case. No threshold is claimed to mean "stable".

## 7. Tests

- **Default suite (no torch):**
  - top-k selection and FVU on known small tensors
  - paraphrase fixture loading and hashes
  - migration
  - worker encoding path with a stub SAE
  - annotation evidence references
  - the comparison alignment refusal
  - API contracts and the OpenAPI snapshot
- **`-m neural`:**
  - SAE load and shapes
  - the gate's FVU bound and negative control
  - bit-identical repeated encoding
  - real capture with `sae: true`, end to end
- **Exit test** (`tests/e2e/test_phase4_exit.py`, neural):
  1. Run the real model and capture layer 3 with `sae: true`.
  2. Encode twice and check the results are identical within 1e-6.
  3. Run annotation.
  4. Check every label shown for the measurement's features resolves, through its evidence references, to a fixture prompt and position whose re-encoding reproduces the recorded activation.

## 8. Risks

| Risk | Mitigation |
|---|---|
| SAE trained on a different tensor than our hook | The gate's FVU bound plus the off-by-one-layer negative control; stop if it fails |
| Labels from 60 short prompts are weak or misleading | `unverified` status everywhere, a visible corpus hash and size, and the UI shows the exemplars rather than only a word |
| Feature differences read as causes | Comparisons are labelled `measured`, and causal wording is avoided in the API and UI (ADR-005) |
| Unclear SAE licence | Local use only; no weights in git or artifacts; recorded in ADR-012 |
| Memory (134 MB per layer on top of the model) | One layer loaded at a time; peak RSS in the gate report |
