# Evaluation results v1

**What this is:** the first evaluation of AI Black Box Lab, run under the protocol frozen in [evaluation_v1.md](../research-protocols/evaluation_v1.md) (commit `14fb674`, committed before any held-out run). All numbers below are generated from the hashed results files in [`evaluation/v1/`](../../evaluation/v1) by [`scripts/render_evaluation.py`](../../scripts/render_evaluation.py); the full tables are in [tables_v1.md](tables_v1.md).

**Setup:** pythia-70m-deduped and its 32k SAE on one Windows laptop CPU; 10 synthetic cases, each with a current and a superseded document, 3 question wordings, with and without the injected fault. Held-out split: 9 cases (54 runs, 252 experiments, 54 captures, 0 failed jobs). Development split: 1 case.

## The headline

1. **Neural evidence did not help diagnosis on this benchmark, and could not have.** The injected fault is a stale document, and the trace shows the document's version. A diagnoser that reads only the trace is right on 54 of 54 held-out runs; adding neural evidence changes nothing (the integrated rule never needs it).
2. **Patching one internal vector does move the model's preference, with controls that hold.** Copying the clean run's early-layer residual at the changed number into the stale run shifts the logit difference toward the current cap by about +0.58 at layer 0 (recovering about 80% of the clean-versus-stale gap), against about 0 for the random-site control, in all 7 cases. The sham control never moved anything (252 of 252 experiments).
3. **That is a statement about one small model in one setup, not an explanation of why answers were wrong.** pythia-70m produced the expected answer in 0 of 54 runs, with either document.

## RQ1: does trace + neural beat trace alone?

| Diagnoser | Held-out accuracy | 95% interval over 9 cases | Notes |
|---|---|---|---|
| Trace-only | 100% | 100%–100% | sees the document version and whether the answer matched |
| Integrated | 100% | 100%–100% | identical to trace-only by construction (stated before the run) |
| Behaviour-only | 50% | 50%–50% | labels every stale run "model error": the answer is wrong with either document |
| Neural-only | 39% | 22%–50% | 12 abstentions (the two excluded cases); on the other 42 runs it says "stale" every time |

- **What it means:** accuracy on this benchmark is decided by the fault being visible in the trace. Neural-only predicted "stale" for every run it could judge because patching the cap number moves the metric in all 7 cases whether or not the run itself had the fault: its evidence is the same for both members of a pair, so it cannot tell them apart. That is a flaw of the neural-only design under this benchmark, which was written down before running; it is not evidence about neural methods in general.
- **What it does not mean:** it does not show neural evidence is useless. It shows this benchmark cannot detect a benefit. A benchmark where the correct document is retrieved but ignored (so the trace is clean) is the test RQ1 actually needs.
- Zero runs were labelled `correct` (the model never matched the expected answer), so correct-answer detection was not exercised.

## RQ2: is the effect specific to the patched site?

Held-out, 7 cases (the two multi-token-cap cases are excluded by rule), change in the logit difference M (current cap minus stale cap), mean over cases and wordings; the mean clean-minus-stale gap is 0.73 (0.36 to 2.13 across cases):

| Site | Layer 0 | Layer 1 | Layer 2 | Layer 3 | Layer 4 | Layer 5 |
|---|---|---|---|---|---|---|
| Cap number (`first_divergent`) | +0.58 | +0.56 | +0.51 | +0.26 | 0.00 | 0.00 |
| Final prompt token (`suffix:1`) | +0.00 | +0.01 | +0.11 | +0.38 | +0.57 | +0.73 |

- The patch beat the random-site control in 7 of 7 cases at layers 0–3 for the cap number and at layers 2–5 for the final token; the random-site control averaged within ±0.005 of zero. Intervals over 7 cases are wide (for example +0.33 to +0.98 at layer 0) and no significance is claimed.
- **Two parts of the grid are structural, not findings:** after layer 3 the cap-number position cannot influence the final prediction (zeros at layers 4–5), and patching the final token at the last layer simply restores the clean logits (recovery 1.00).
- **Reading:** early residuals at the changed number carry most of what separates the two documents; later layers move that information to the final position. This is a measurement under intervention in a 6-layer model.

## RQ3: is it stable across wordings?

- Top-16 SAE feature overlap (Jaccard) at the final prompt token across the three wordings: mean 0.58 (no fault) and 0.60 (stale), range 0.39 to 0.88. About 40% of the active features change when only the question is reworded.
- The spread of the patch effect across wordings is small where the effect is large: about 0.05 at the cap number for layers 0–3 (mean effect 0.26–0.58) and 0.06–0.08 at the final token for layers 3–5 (mean effect 0.38–0.73).
- No threshold is claimed to define "stable".

## RQ4: what does it cost?

| Item | Measured (held-out run) |
|---|---|
| A real-model run | 206 ms mean, 227 ms p95 |
| Persisting spans and events | 10.9 ms (5.3% of the run) |
| Read-only hook overhead | +1.1% (62.8 ms to 63.5 ms per forward pass) |
| SAE encode (one vector) | 10.2 ms |
| Capture job (replay + encode) | 147 ms |
| One experiment (25 forward passes) | 1.68 s mean |
| Full held-out evaluation | 13 s to queue, 435 s to run 306 jobs |
| Peak memory | 856 MB |
| Disk | 3.0 MB database, 1.6 MB artifacts |
| API reads (in process) | p95 11–23 ms; the findings endpoint, which re-verifies files, 56 ms (target: under 500 ms) |
| GPU memory | not measured (no GPU) |

Rust was not adopted: see [ADR-016](../adr/adr-016.md).

## Failure modes and limits

- **Small and narrow:** 9 held-out cases, 1 development case, one question template and its paraphrases, synthetic documents, one 70M model. Bootstrap intervals over so few cases are rough.
- **The benchmark limits RQ1:** the fault is visible in the trace, and the model is too weak to answer correctly. A harder benchmark and a stronger model are needed before concluding anything about neural diagnosis.
- **Exclusions:** `case_0008` and `case_0010` have two-token caps and are not in RQ2 or RQ3 (chosen by rule before running). Abstentions count as wrong in RQ1.
- **Feature labels** come from 60 short fixture prompts and are unverified; they were not evaluated here.
- **Timing** is one machine, one run of each split; it is not a benchmark of other hardware. The first, slower development run was discarded and redone on a clean tree because its code version was marked `+dirty`.
- **Not tested:** other models or layers' SAEs, larger corpora, adversarial inputs, concurrent users.

## ADD checklists

**§17.2 launch checklist:** fresh checkout runs without any paid account (checked in a clean clone at each phase) ✔ · stale-document demo with a complete trace ✔ · trace links to invocation, document hash and version, token IDs (opt-in) ✔ · tiny CPU model passes the numerical gate ✔; larger-model gate not attempted · selected activation stored as a verified artifact ✔ · SAE features labelled inferred ✔ · clean/corrupt/patch/sham matrix runs on frozen fixtures ✔ · effect summary states metric, baselines, controls and limits ✔ · reports link to manifests and asset hashes ✔ · no content captured without opt-in ✔.

**§20.2 zero-cost checks:** API and dashboard start with no credentials ✔ · synthetic run gives trace, SQLite record and verifiable artifact ✔ · standard run and capture on CPU ✔ · default caps on capture size, job time and disk ✔ · no integration can create a billable resource ✔ · backup and restore documented and drilled ✔ · **experiment export/import (free-notebook handoff) is not built** (deferred in ADR-013) and the "free notebook unavailable → blocked_resource" check is therefore only partly exercised (the status exists for out-of-memory) ✘.

## What to do next

A benchmark where retrieval is correct but the model ignores it; a model large enough to sometimes answer correctly (which needs the notebook handoff or a GPU); evaluating the feature labels; and a second evaluator for the diagnosers. None is started.

---

# Appendix: generated tables

## held-out split

Results file hash `3d025e7f65261211…`, code commit `b83fd584e653`, protocol commit `14fb674ad57a`. 54 runs over 9 cases; jobs {'completed': 306}; failures 0.

### RQ1: diagnosis

| Diagnoser | Accuracy | 95% interval over cases | Abstentions |
|---|---|---|---|
| behaviour_only | 50% | 50% to 50% | 0 |
| integrated | 100% | 100% to 100% | 0 |
| neural_only | 39% | 22% to 50% | 12 |
| trace_only | 100% | 100% to 100% | 0 |

Confusion (rows: truth; columns: prediction)

- behaviour_only: model_error_with_correct_context → {'model_error_with_correct_context': 27}; retrieval_stale → {'model_error_with_correct_context': 27}
- integrated: model_error_with_correct_context → {'model_error_with_correct_context': 27}; retrieval_stale → {'retrieval_stale': 27}
- neural_only: model_error_with_correct_context → {'abstain': 6, 'retrieval_stale': 21}; retrieval_stale → {'abstain': 6, 'retrieval_stale': 21}
- trace_only: model_error_with_correct_context → {'model_error_with_correct_context': 27}; retrieval_stale → {'retrieval_stale': 27}

### RQ2: patching specificity (change in M, mean over cases)

| Site | Layer | Cases | Mean change | 95% interval | Random site | Patch above random | Mean recovery | Sham failures |
|---|---|---|---|---|---|---|---|---|
| first_divergent | 0 | 7 | +0.584 | +0.331 to +0.983 | -0.0022 | 100% | 0.80 | 0 |
| first_divergent | 1 | 7 | +0.559 | +0.303 to +0.963 | -0.0022 | 100% | 0.75 | 0 |
| first_divergent | 2 | 7 | +0.507 | +0.242 to +0.907 | +0.0027 | 100% | 0.64 | 0 |
| first_divergent | 3 | 7 | +0.257 | +0.081 to +0.555 | +0.0036 | 100% | 0.27 | 0 |
| first_divergent | 4 | 7 | +0.000 | -0.000 to +0.000 | +0.0007 | 14% | 0.00 | 0 |
| first_divergent | 5 | 7 | +0.000 | +0.000 to +0.000 | +0.0000 | 0% | 0.00 | 0 |
| suffix:1 | 0 | 7 | +0.004 | -0.007 to +0.021 | -0.0033 | 71% | -0.00 | 0 |
| suffix:1 | 1 | 7 | +0.014 | -0.001 to +0.036 | -0.0022 | 57% | 0.01 | 0 |
| suffix:1 | 2 | 7 | +0.113 | +0.045 to +0.227 | -0.0045 | 100% | 0.13 | 0 |
| suffix:1 | 3 | 7 | +0.377 | +0.210 to +0.623 | -0.0009 | 100% | 0.53 | 0 |
| suffix:1 | 4 | 7 | +0.567 | +0.348 to +0.914 | -0.0001 | 100% | 0.81 | 0 |
| suffix:1 | 5 | 7 | +0.730 | +0.430 to +1.213 | +0.0000 | 100% | 1.00 | 0 |

### RQ3: stability across the 3 question wordings

- Feature overlap (Jaccard of top-16, layer 3), fault `none`: mean 0.58, range 0.39 to 0.88 over 27 wording pairs
- Feature overlap (Jaccard of top-16, layer 3), fault `stale_version`: mean 0.60, range 0.45 to 0.88 over 27 wording pairs
- Standard deviation of the change in M across wordings (mean over cases): first_divergent L0: 0.054, first_divergent L1: 0.051, first_divergent L2: 0.052, first_divergent L3: 0.065, first_divergent L4: 0.000, first_divergent L5: 0.000, suffix:1 L0: 0.012, suffix:1 L1: 0.014, suffix:1 L2: 0.023, suffix:1 L3: 0.060, suffix:1 L4: 0.080, suffix:1 L5: 0.071

### RQ4: cost

- Run with pythia: mean 206 ms, p95 227 ms; persisting spans and events 10.9 ms (5.3% of the run)
- Run with the fixture model (no model): 29.5 ms, of which persistence 7.7 ms (26%)
- Capture job (replay + SAE encode): mean 147 ms
- Experiment (5 repeats x 5 conditions): mean 1.68 s, p95 2.05 s
- Forward pass: unhooked 62.8 ms, with read-only hook 63.5 ms (+1.1%); SAE encode 10.2 ms
- Queueing 13 s, job drain 435 s; peak memory 856 MB; disk: database 3.0 MB, artifacts 1.6 MB; GPU memory: not measured (no GPU)
- Excluded from experiments: case_0008 (METRIC_TOKENS_INVALID), case_0010 (METRIC_TOKENS_INVALID)

## development split

Results file hash `49a8b587eaf6ef8a…`, code commit `d1545c910cff`, protocol commit `14fb674ad57a`. 6 runs over 1 cases; jobs {'completed': 42}; failures 0.

### RQ1: diagnosis

| Diagnoser | Accuracy | 95% interval over cases | Abstentions |
|---|---|---|---|
| behaviour_only | 50% | 50% to 50% | 0 |
| integrated | 100% | 100% to 100% | 0 |
| neural_only | 50% | 50% to 50% | 0 |
| trace_only | 100% | 100% to 100% | 0 |

Confusion (rows: truth; columns: prediction)

- behaviour_only: model_error_with_correct_context → {'model_error_with_correct_context': 3}; retrieval_stale → {'model_error_with_correct_context': 3}
- integrated: model_error_with_correct_context → {'model_error_with_correct_context': 3}; retrieval_stale → {'retrieval_stale': 3}
- neural_only: model_error_with_correct_context → {'retrieval_stale': 3}; retrieval_stale → {'retrieval_stale': 3}
- trace_only: model_error_with_correct_context → {'model_error_with_correct_context': 3}; retrieval_stale → {'retrieval_stale': 3}

### RQ2: patching specificity (change in M, mean over cases)

| Site | Layer | Cases | Mean change | 95% interval | Random site | Patch above random | Mean recovery | Sham failures |
|---|---|---|---|---|---|---|---|---|
| first_divergent | 0 | 1 | +0.198 | +0.198 to +0.198 | +0.0038 | 100% | 1.17 | 0 |
| first_divergent | 1 | 1 | +0.175 | +0.175 to +0.175 | +0.0028 | 100% | 1.04 | 0 |
| first_divergent | 2 | 1 | +0.130 | +0.130 to +0.130 | +0.0015 | 100% | 0.78 | 0 |
| first_divergent | 3 | 1 | +0.039 | +0.039 to +0.039 | +0.0002 | 100% | 0.23 | 0 |
| first_divergent | 4 | 1 | +0.000 | +0.000 to +0.000 | +0.0006 | 0% | 0.00 | 0 |
| first_divergent | 5 | 1 | +0.000 | +0.000 to +0.000 | +0.0000 | 0% | 0.00 | 0 |
| suffix:1 | 0 | 1 | -0.000 | -0.000 to -0.000 | +0.0007 | 0% | -0.00 | 0 |
| suffix:1 | 1 | 1 | -0.004 | -0.004 to -0.004 | +0.0011 | 0% | -0.02 | 0 |
| suffix:1 | 2 | 1 | -0.031 | -0.031 to -0.031 | +0.0042 | 0% | -0.19 | 0 |
| suffix:1 | 3 | 1 | +0.012 | +0.012 to +0.012 | -0.0002 | 100% | 0.08 | 0 |
| suffix:1 | 4 | 1 | +0.146 | +0.146 to +0.146 | -0.0021 | 100% | 0.85 | 0 |
| suffix:1 | 5 | 1 | +0.169 | +0.169 to +0.169 | +0.0000 | 100% | 1.00 | 0 |

### RQ3: stability across the 3 question wordings

- Feature overlap (Jaccard of top-16, layer 3), fault `none`: mean 0.63, range 0.52 to 0.78 over 3 wording pairs
- Feature overlap (Jaccard of top-16, layer 3), fault `stale_version`: mean 0.59, range 0.45 to 0.78 over 3 wording pairs
- Standard deviation of the change in M across wordings (mean over cases): first_divergent L0: 0.035, first_divergent L1: 0.026, first_divergent L2: 0.014, first_divergent L3: 0.014, first_divergent L4: 0.000, first_divergent L5: 0.000, suffix:1 L0: 0.003, suffix:1 L1: 0.003, suffix:1 L2: 0.009, suffix:1 L3: 0.021, suffix:1 L4: 0.045, suffix:1 L5: 0.029

### RQ4: cost

- Run with pythia: mean 207 ms, p95 390 ms; persisting spans and events 10.2 ms (4.9% of the run)
- Run with the fixture model (no model): 26.6 ms, of which persistence 7.1 ms (27%)
- Capture job (replay + SAE encode): mean 163 ms
- Experiment (5 repeats x 5 conditions): mean 1.62 s, p95 1.90 s
- Forward pass: unhooked 64.2 ms, with read-only hook 66.4 ms (+3.5%); SAE encode 10.9 ms
- Queueing 2 s, job drain 60 s; peak memory 824 MB; disk: database 0.6 MB, artifacts 0.2 MB; GPU memory: not measured (no GPU)

## API latency (held-out database, in-process, 200 requests each)

| Endpoint | p50 ms | p95 ms | max ms |
|---|---|---|---|
| GET /v1/runs/{id} | 17.2 | 22.6 | 127.7 |
| GET /v1/invocations/{id} | 10.1 | 11.7 | 17.7 |
| GET /v1/artifacts/{id} | 11.6 | 13.1 | 50.7 |
| GET /v1/invocations/{id}/measurements | 10.2 | 11.5 | 31.3 |
| GET /v1/measurements/{id}/features | 11.9 | 14.1 | 69.3 |
| GET /v1/experiments/{id} | 10.3 | 12.4 | 16.5 |
| GET /v1/experiments/{id}/results | 10.3 | 11.7 | 13.3 |
| GET /v1/runs/{id}/findings | 45.0 | 56.2 | 94.6 |

## Trace persistence against the SQLite floor (Rust gate)

- Fixture-model run: 22.1 ms median; persistence 7.2 ms median (p95 8.8 ms), 33% of the run
- The same 5 transactions through raw sqlite3: 4.7 ms; Python overhead above that floor: 2.6 ms
