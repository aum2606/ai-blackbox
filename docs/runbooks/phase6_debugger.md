# Runbook: Phase 6 (investigation, reports, reproduction, access)

Builds on the earlier runbooks. Decisions are in [ADR-014](../adr/adr-014.md). Findings and reports work for any run; reproduction of experiments and captures needs the `neural` group.

```bash
uv sync --group neural
uv run alembic upgrade head
```

## Investigate one run

Open `http://127.0.0.1:5173/?run=<run_id>`. Below the trace:

- **Evidence graph:** the document, the model call, captured layers, candidate feature labels and experiments. Thick lines are intervention results, thin lines are observed or measured, dashed lines are unverified labels.
- **Findings:** sentences built from fixed templates over stored evidence, each labelled `observed`, `measured`, `inferred` or `intervened`, with its caveats. Nothing is generated prose.
- **Missing data:** what is not available (no opt-in, no captures, a failed job, an excluded case), so absence is not read as a result.
- **Researcher notes:** your interpretation, stored as `inferred` under your name. Notes are never edited; add another to correct one.

In the activation table, select a cell to see that activation's SAE features.

## Export a report

Press **Export report**, or:

```bash
curl -X POST localhost:8000/v1/reports -H "content-type: application/json" -d '{"run_id": "<run_id>"}'
curl localhost:8000/v1/reports/<report_id> -o report.json
curl localhost:8000/v1/reports/<report_id>/markdown -o report.md
```

The JSON is the report; the Markdown is rendered only from it. Both are stored as checksummed artifacts and are never changed; export again for a newer state. Token IDs and text are included only if the run opted in to content capture. `code_commit` ends in `+dirty` if the tree had uncommitted changes.

## Reproduce a report

```bash
uv run python -m experiment_worker reproduce report.json
```

It works on a temporary, empty database. It re-runs every completed experiment from its stored manifest and replays captured activations and SAE features from the report's token IDs, then prints each reported and reproduced value. It exits with an error on any mismatch.

| Refusal | Meaning |
|---|---|
| `REPORT_TAMPERED` | The file does not match its own hash |
| `FIXTURES_CHANGED` | The fixture documents differ from those used |
| `REVISION_MISMATCH` | The pinned model or SAE revision differs |
| `MANIFEST_MISMATCH` | A manifest no longer resolves to its stored hash |

The hash detects accidental or careless edits. It is not a signature: someone who edits a report can recompute the hash, and then only the reproduction run can show the values are wrong.

## Access control

By default the API serves only this machine: a request from another address is refused, even if the server was started on the wrong interface. To listen elsewhere, set a token and pass the same host to both:

```bash
export BLACKBOX_API_TOKEN="<a long random value>"
export BLACKBOX_BIND_HOST=0.0.0.0
uv run uvicorn blackbox_api.app:app_from_env --factory --host 0.0.0.0
```

Every `/v1` call except `/v1/health` then needs `Authorization: Bearer <token>`. Run the dashboard dev server with the same `BLACKBOX_API_TOKEN` in its environment; it adds the header, so the browser never holds the token. The dashboard itself listens on loopback only.

Limits: one shared token gives full access; there are no users, roles or audit trail; there is no TLS, so do not send the token over an untrusted network; behind a reverse proxy on the same machine every request looks local, so set a token there. Use synthetic data only.

## Checks

```bash
uv run pytest            # no torch needed
uv run pytest -m neural  # model and SAE cached
```
