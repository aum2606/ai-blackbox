# Evaluation protocol v1 (frozen before any held-out run)

**Status:** frozen when this file is committed; the commit precedes every held-out run, and the results cite its hash. Governs ADD RQ1–RQ4 and ADR-015. A change after the held-out run needs a new protocol version, not an edit.

## Data

- **Model and SAE:** pythia-70m-deduped and `sae-pythia-70m-deduped-32k` at the pinned revisions, CPU, layer 3 for features.
- **Development split:** `case_0007`. **Held-out split:** `case_0001` to `0006`, `0008`, `0009`, `0010` (9 cases).
- **Runs:** every case × fault (`none`, `stale_version`) × question wording (0, 1, 2), with the real model and content capture on: 6 development runs, 54 held-out runs.
- **Captures:** each run is captured at the final prompt token, layer 3, with SAE features.
- **Experiments:** for every case whose caps are single tokens (all but `0008`, `0010`), every wording, layers 0–5, sites `first_divergent` and `suffix:1`, 5 repeats, seed 42.
- The development split is run first. No rule below changes after the held-out split starts.

## Ground truth (from the fixtures, never from system output)

| Label | Applies when |
|---|---|
| `retrieval_stale` | the stale-version fault was injected |
| `model_error_with_correct_context` | no fault, and the answer does not equal the expected answer |
| `correct` | no fault, and the answer equals the expected answer |

## RQ1: diagnosers

Each is a pure function over stored evidence and sees only what its name allows. A diagnoser with no evidence **abstains**, and an abstention counts as wrong (it is also reported separately).

| Diagnoser | Sees | Rule |
|---|---|---|
| Trace-only | Whether the retrieved document was superseded; whether the answer matched | Superseded → `retrieval_stale`; else answer matches → `correct`; else → `model_error_with_correct_context` |
| Behaviour-only | Whether the answer matched; whether the answer from the paired no-fault run (the current document) matched | Answer matches → `correct`; else paired answer matches → `retrieval_stale`; else → `model_error_with_correct_context` |
| Neural-only | The `first_divergent` layer-0 experiment of the run's case and wording: its change in M. No retrieval, document or answer information | Change ≥ 0.1 → `retrieval_stale`; else → `model_error_with_correct_context`. It never outputs `correct`. No experiment (excluded cases) → abstain |
| Integrated | Everything | Trace-only. Neural evidence is consulted only if trace-only cannot decide, and trace-only is always decisive: this is pre-registered as a no-op |

- **Reported:** accuracy, the 3×3 confusion matrix with abstentions, and a 95% percentile bootstrap interval over **cases** (10,000 resamples, seed 42). Development and held-out are reported separately.
- **Stated in advance:** trace-only and integrated are expected to be at ceiling. Behaviour-only is expected to fail on stale runs because pythia-70m answers wrongly with either document. Neural-only sees the same evidence for both members of a fault pair, so it cannot exceed about 50% on this design. None of this is changed if it occurs.

## RQ2: causal specificity

For each held-out case with single-token caps, site and layer: the mean change in M over the 3 wordings, the mean random-site change, and the share of cases where the patch change exceeds the random-site change. Reported with a case-level bootstrap interval of the mean change and the count of experiments whose sham control failed. Recovery is reported only where the clean/corrupt gap is at least 0.1. No significance is claimed.

## RQ3: stability

For each held-out case with SAE captures: the Jaccard overlap of the top-16 features at the final prompt token across wording pairs (0-1, 0-2, 1-2), per fault; and the standard deviation across wordings of the change in M per site and layer. No threshold is declared to mean "stable".

## RQ4: cost

Per run and per job: wall time (fixture model against pythia), capture time, SAE encoding time, experiment time, hooked against unhooked forward pass, peak RSS, database and artifact bytes, and in-process API p95 latency (200 requests per endpoint, no network). GPU memory is "not measured" (no GPU).

## Rust gate (ADD §15)

Measured: time spent persisting spans and events, per run. Rust would be considered only if that is at least 20% of the non-model run time, or its p95 exceeds 50 ms per run. Model computation is excluded.
