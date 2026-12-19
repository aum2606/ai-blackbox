# Phase 7 Implementation Plan: Evaluation, Hardening and the Rust Decision

> **Status:** Draft for maintainer review · **Date:** 2026-12-17
> **Governs:** `rules_v1.1.md` (mandatory), ADD v1.1 §2.2 (RQ1–RQ4), §5.4, §8.5, §10, §11.2, §13 Phase 7, §15 (Rust gate); ADR-001, ADR-005.
> **Goal (ADD §13):** Establish whether the combined method provides measurable value.
> **Exit test (ADD §13):** A documented evaluation identifies both gains and failure modes, not merely a functioning interface.

## 1. Decisions (confirmed this session)

| # | Decision | Choice |
|---|---|---|
| D1 | RQ1, diagnosis baselines | **Run it and report it honestly.** Four rule-based diagnosers and the ground-truth labels are pre-registered before any held-out case runs. The result is published even if it shows that neural evidence adds nothing on this benchmark. That outcome is expected: the injected fault is visible in the trace, and pythia-70m answers wrongly even with the right document |
| D2 | Retention | **Raw content expires after 30 days** (`RETENTION_RAW_DAYS=30`). A purge command deletes expired raw artifacts, writes an audit record and marks the affected runs "replay unavailable". Derived results are kept |

Recorded as **ADR-015**. ADR-016 then records the Rust decision from measured data (§6).

## 2. Scope

**In scope (ADD §13 Phase 7)**

1. A pre-registered evaluation protocol with a frozen split between development and held-out cases.
2. **RQ1:** trace-only, behaviour-only, neural-only and integrated diagnosers, compared on held-out runs.
3. **RQ2:** causal specificity across cases, with uncertainty.
4. **RQ3:** stability across paraphrases.
5. **RQ4:** cost, profiled for the API and the worker.
6. Hardening:
   - retention enforcement with deletion audit
   - a backup and restore drill
   - a written threat-model review
7. The Rust adoption gate, decided from the profile.
8. Published results: `docs/evaluation/results_v1.md`, with negative findings and limitations.

**Out of scope**

- Larger models or a GPU.
- A harder benchmark (D1 records this as the main limitation).
- Notebook export.
- A Rust prototype, unless the profile shows the gate is met. It is expected not to be.

## 3. Evaluation protocol (frozen before any held-out run)

`docs/research-protocols/evaluation_v1.md` is committed **before** the held-out runs. It fixes the following.

**Case split**
- Development: `case_0007`, the case used in Phases 3–6.
- Held-out: `case_0001`–`0006` and `case_0009`, that is, all 8 eligible cases minus development.
- Excluded by the Phase 5 rule: `case_0008` and `case_0010`. They are still diagnosed for RQ1, because diagnosis needs no single-token metric.

**Conditions**
- Every case × retrieval fault (`none`, `stale_version`) × question wording (0, 1, 2), using the real model.
- That is 54 held-out runs, 6 development runs, and 60 runs in all.

**Ground truth, from the fixtures, never from system output**

| Label | When it applies |
|---|---|
| `retrieval_stale` | The stale-version fault was injected |
| `model_error_with_correct_context` | No fault, and the answer does not match |
| `correct` | No fault, and the answer matches |

**RQ1 diagnosers** (pure functions over stored evidence, each given only what its name allows)

| Diagnoser | What it may see | Rule |
|---|---|---|
| Trace-only | Retrieved document validity and answer correctness | Superseded document → `retrieval_stale`; otherwise answer wrong → model error; otherwise `correct` |
| Behaviour-only | Answer correctness of the run and of its counterfactual run with the document replaced (the paired run) | Answer changes to correct after replacement → `retrieval_stale`. Wrong in both → model error |
| Neural-only | Capture and patch results, with **no** retrieval metadata | `first_divergent` patching at the earliest layer moves M by at least 0.1 toward the other run → `retrieval_stale`; else model error; never `correct`, because it cannot see the answer |
| Integrated | Everything | Trace-only, with neural evidence used only to break a tie that trace-only marks unclear. Pre-registered as a no-op when trace-only is decisive |

- **Reporting:** accuracy, a per-label confusion matrix, and a 95% bootstrap interval over cases (10,000 resamples, seed 42). Held-out and development are reported separately.
- **Expected result, stated before running:** trace-only and integrated are at ceiling, and neural-only is near chance. This is not hidden if it happens.

**RQ2: specificity.** For each held-out case: a layer sweep at `first_divergent` and at `suffix:1`. Reported per site:
- the mean Δ and the share of cases where Δ exceeds the random-site control
- a bootstrap 95% interval over cases

Recovery is only reported where the gap is at least 0.1.

**RQ3: stability.** For each held-out case and site:
- the Jaccard overlap of the top-k SAE features at the final prompt token across wordings 0/1/2 (layer 3)
- the standard deviation of Δ across wordings

No threshold is claimed to mean "stable".

**RQ4: cost**, measured per run:
- wall time of a fixture-model run against a pythia run
- capture overhead (hooked against unhooked forward pass)
- SAE encode time
- experiment time
- peak RSS
- artifact bytes, with the database and artifact disk use for the whole evaluation
- API p95 latency for the main GET endpoints on that database (200 requests each, local)

There is no GPU, so VRAM is reported as "not measured".

## 4. Build order (one commit each, no co-author trailer)

| # | Commit | Contents | Acceptance check |
|---|---|---|---|
| 1 | `docs(adr): ADR-015 + evaluation protocol` | Protocol §3, frozen, plus the ADR | Committed before step 6 runs |
| 2 | `feat(worker): drain mode` | `python -m experiment_worker drain` processes every queued capture and experiment with **one** model load. Needed to run about 300 jobs in reasonable time | Stub test: all queued jobs complete, one adapter load |
| 3 | `feat(evaluation): diagnosers + metrics` | `packages/evaluation/`: the four pure diagnosers, accuracy and confusion matrix, a seeded bootstrap, Jaccard and the summary tables | Unit tests on hand-built evidence, including the neural-only blind spot and bootstrap determinism |
| 4 | `feat(evaluation): runner` | `python -m experiment_worker evaluate --split held_out` creates the runs, queues captures and sweeps, drains them, and writes `evaluation/v1/results.json`, a hashed artifact listing every run and experiment ID | Stub test of the whole pipeline |
| 5 | `feat(profiling): RQ4 + Rust gate data` | Timing hooks, `scripts/profile_api.py` (p95 latency) and a profile of trace ingestion against model time | Numbers written to the results file |
| 6 | *(run, not code)* | Run the development split, then the held-out split, on this machine | A completed results file, with failures listed |
| 7 | `feat(store): retention + purge audit` | Migration 0007 adds `deletion_audit`. `python -m experiment_worker purge [--dry-run]` deletes expired raw artifacts (prompt and token ID artifacts and stored answer text), records what, when and why, and marks runs `replay_unavailable`. Reports and the API show it | Tests: dry run changes nothing; purge removes only expired raw content; audit written; reproduce reports "token IDs purged" rather than failing obscurely |
| 8 | `feat(ops): backup + restore drill` | `backup <dir>` uses the SQLite online backup and copies artifacts. `restore <dir>` checks every artifact hash before switching. The drill result is recorded | Test: backup, delete, restore, then every artifact verifies and a report reproduces |
| 9 | `docs(security): threat-model review` | `docs/security/threat_model_review_v1.md` covers ADD §10.1 threats against what is actually built, and lists residual risks | Reviewed |
| 10 | `docs(adr): ADR-016 Rust decision` | Decision from the measured profile (§6) | Numbers cited |
| 11 | `docs(evaluation): results v1` | `docs/evaluation/results_v1.md` holds RQ1–RQ4 tables, intervals, negative findings, failure modes and limitations, and links every number to the results artifact hash. README roadmap updated. Tag `v1.0-research-demo`; push only when you say so | The ADD §17.2 launch checklist is walked and each item marked |

## 5. Retention rules (D2)

- **Expires** (`RETENTION_RAW_DAYS`, default 30, counted from `created_at`):
  - artifacts in category `raw` that hold content: prompt snapshots, token-ID sequences, activation tensors
  - `runs.answer_text`
- **Kept:**
  - fixture documents, which are synthetic and also in git
  - derived artifacts: experiment results and reports
  - measurement summaries, SAE encodings and hashes, so a report stays readable
- **After a purge:**
  - capture and reproduce for that run answer `REPLAY_UNAVAILABLE` (ADD §11.2)
  - reports list the purge under missing data
  - nothing is silently re-created
- **Audit:** a row records each deletion: artifact ID, its hash, category, reason, rule and time. The audit is never purged.

## 6. Rust gate (ADD §15, ADR-001)

Rust is considered only if trace or event ingestion takes **at least 20% of run wall time**, or more than 50 ms p95 per run. This is measured across the evaluation runs. Model forward passes are excluded, because Rust would not replace PyTorch.

The expected outcome is that ingestion is a few milliseconds against hundreds of milliseconds of model time. ADR-016 would then record "not adopted" with the numbers and when to revisit.

## 7. Time and resources on this machine

| Item | Estimate |
|---|---|
| 60 real-model runs | About 1 minute total. The model is loaded once per CLI call, so the runner keeps one in-process backend |
| Captures with SAE | 54 held-out plus 6 development. Seconds each |
| Experiments | 7 held-out cases × 3 wordings × 6 layers × 2 sites = 252, plus 36 development. About 3 s each with one model load, so 15–20 minutes |
| Disk | Tensors at about 2 KB each, small result JSONs, well under the 1 GiB quota |

## 8. Risks

| Risk | Mitigation |
|---|---|
| Choosing rules after seeing results | The protocol commit precedes the held-out run; its hash is cited in the results |
| A ceiling or near-chance RQ1 looks like a failure of the project | It is reported as the finding it is: on a benchmark where faults are visible in the trace, neural evidence does not help diagnosis. The next benchmark is named in the results |
| Too few cases for meaningful intervals (7 held-out) | Intervals are shown with n, and no significance claims are made |
| Purge deletes something needed | Dry run first, raw content only, an audit row per file, and a backup step in the runbook before purging |
| Restore overwrites a good database | Restore refuses a non-empty target unless `--force`, and verifies every hash before switching |
