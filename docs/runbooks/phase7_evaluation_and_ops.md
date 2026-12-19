# Runbook: Phase 7 (evaluation, retention, backup)

Needs the `neural` group for the evaluation (`uv sync --group neural`); retention, backup and restore do not. Decisions: [ADR-015](../adr/adr-015.md), [ADR-016](../adr/adr-016.md). Results: [results_v1.md](../evaluation/results_v1.md).

## Re-run the evaluation

The protocol is frozen in [evaluation_v1.md](../research-protocols/evaluation_v1.md). Run the development split, commit its results, then the held-out split, from a clean git tree (the results record the code commit, and mark it `+dirty` otherwise):

```bash
uv run python -m experiment_worker evaluate --split development
uv run python -m experiment_worker evaluate --split held_out        # about 8 minutes
uv run python scripts/profile_api.py .local/evaluation-held_out evaluation/v1/api_profile_held_out.json
uv run python scripts/profile_ingest.py evaluation/v1/ingest_profile.json
uv run python scripts/render_evaluation.py evaluation/v1 docs/evaluation/tables_v1.md
```

Each split works in a new `.local/evaluation-<split>` folder and refuses to reuse one. Results go to `evaluation/v1/results_<split>.json`, hashed; CPU results should repeat to within floating-point noise, but timings will differ from the published ones. Do not run other heavy programs meanwhile: the cost numbers would be distorted.

## Retention (default 30 days)

Prompt snapshots, token IDs, activation tensors and stored answers expire after `RETENTION_RAW_DAYS` (default 30). Fixture documents, experiment results, reports, summaries and hashes are kept.

```bash
uv run python -m experiment_worker purge --dry-run   # what would go; changes nothing
uv run python -m experiment_worker purge             # deletes, audits, marks runs
```

Each deletion adds a row to `deletion_audit`, which is never purged. A purged run answers captures with `REPLAY_UNAVAILABLE`, its artifacts report `ARTIFACT_PURGED`, and its reports list the purge under missing data. A report exported earlier still holds its own copy of whatever it recorded, and can still be reproduced from that file. Take a backup before a first purge: deletion cannot be undone.

## Backup and restore

Stop the API and the worker first.

```bash
uv run python -m experiment_worker backup backups/2026-12-19
uv run python -m experiment_worker restore backups/2026-12-19            # into an empty location
uv run python -m experiment_worker restore backups/2026-12-19 --force    # replace existing data
```

`backup` takes a consistent SQLite snapshot and copies the artifacts, with a manifest hash. `restore` first checks SQLite's integrity, the database hash and every stored file, and refuses a damaged backup without touching anything. With `--force` the existing database and artifacts are renamed to `*.replaced-<time>`, not deleted. If the backup is from an older release, run `alembic upgrade head` after restoring.

## Rust

Not adopted: see ADR-016. `scripts/profile_ingest.py` re-measures it.
