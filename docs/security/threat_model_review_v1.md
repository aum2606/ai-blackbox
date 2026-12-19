# Threat-model review v1 (ADD §10.1, ADR-014, ADR-015)

**Date:** 2026-12-19 · **Scope:** what is built at `v1.0-research-demo`, not what is planned. **Method:** each threat in ADD §10.1 is checked against the code and its tests; residual risk is stated, not argued away. This is a self-review, not an independent audit.

| Threat (ADD §10.1) | What is built | Evidence | Residual risk |
|---|---|---|---|
| Accidental prompt leakage | Prompts, answers and token IDs stored only on per-run opt-in. Spans carry hashes, not text, unless opted in. Reports carry text and token IDs only for opted-in runs. Raw content expires after `RETENTION_RAW_DAYS` (30) with a permanent audit row | `test_pipeline` (no stored text without opt-in), `test_report` (hashes only), `test_retention` | Opt-in runs keep content for 30 days; operators who raise the limit keep it longer. Logs are not scanned for content (none is logged by our code) |
| Cross-run data exposure | One project, one database: there is no tenant boundary. Any reader of the API sees every run | n/a | Accepted for the single-user research setting. Not suitable for several users |
| Malicious imported artifacts | There is no artifact import in v1 (notebook import is deferred). Artifact paths come from the database and are checked to stay under the store root on every read, write and purge | `test_artifact_store` (path escape), `test_retention` (purge never leaves the store) | The database file itself is trusted: someone who can edit it can point reads at other paths inside the store root only |
| Oversized capture requests (DoS) | Capture byte estimate and `MAX_CAPTURE_BYTES`, an artifact quota, a job timeout (checked after the fact), single-worker queue | `test_capture_plan`, `test_artifact_store` (quota), `test_worker` | A hung capture is not interrupted. API request bodies other than captures have no size cap beyond field limits (notes are 2,000 characters) |
| Prompt injection in retrieved text | Fixtures are synthetic and fixed. Retrieved text is data: it is never executed or sent anywhere. The "model" cannot call tools | by construction | A real RAG corpus would need its own review |
| Unauthorized experiment execution | Experiments run only from validated manifests (intervention enums, bounded repeats). No user code runs. API refuses non-local peers without a token, and requires the token when one is set | `test_api_experiments`, `test_api_access` | One shared token gives full access. No users, roles or audit of who called what. No TLS. DNS-rebinding against a localhost API was not tested |
| Untrusted checkpoint code | `trust_remote_code=False`, safetensors weights only, pinned revisions, SAE loaded as plain tensors | `PythiaAdapter`, `TopKSAE.from_pretrained` | Model downloads are verified by Hugging Face's own hashing only. The SAE repository states no licence |
| Secrets in traces, logs, errors | No secret is stored. The API token is read from the environment, compared in constant time and not logged. Errors are structured and carry no stack traces | `test_api_access` (token absent from logs), `test_api` (500 hides details) | The token sits in the environment and in the dashboard dev server's process |
| Report tampering | Reports are self-hashed and stored as checksummed artifacts; `reproduce` refuses a changed report and re-runs its values | `test_report`, `test_reproduce` | The hash is not a signature: an editor can recompute it. Only a reproduction run exposes false values |
| Data loss | Hash-verified backup and restore; restore refuses damaged backups and keeps replaced data renamed. Deletions are audited | `test_backup`, the drill below | Backups are local copies. Stop the API before backing up or restoring (not enforced) |
| Unintended cost | No paid service is used or reachable. Optional downloads (model, SAE) are explicit | rules §12, ADR-008 | Free-tier terms of Hugging Face are not monitored |

## Backup and restore drill (2026-12-19, real data)

The 54-run held-out evaluation database (migration 0006): `backup` copied 444 artifact files (1.6 MB) in 5.7 s; `restore` into an empty location verified every hash and finished in 7.2 s; the restored database passed SQLite's integrity check with 444 artifacts and 54 runs; `alembic upgrade head` then migrated it. A first attempt crashed on this older-schema backup; that was fixed and tested (`test_a_backup_from_before_the_retention_migration_still_verifies`).

## Retention drill

On the same data, `purge --dry-run` at the default 30 days listed nothing (everything is new); with `--days 0` it listed 174 distinct raw artifacts and 54 stored answers. The destructive path is covered by `test_retention` on synthetic ages.

## Not reviewed

Network deployment, multi-user operation, real-user data, supply-chain review of Python and npm dependencies (versions are pinned in lock files; no vulnerability scan was run), and the browser-side behaviour of the dashboard beyond what the tests render.
