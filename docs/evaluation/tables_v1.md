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
