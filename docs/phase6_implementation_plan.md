# Phase 6 Implementation Plan: Research Debugger and Report Export

> **Status:** Draft for maintainer review · **Date:** 2026-12-17
> **Governs:** `rules_v1.1.md` (mandatory), ADD v1.1 §2.1, §5.3 (`findings`, `finding_evidence`), §6.1 (`POST /v1/reports`), §9, §10.2, §13 Phase 6; ADR-005.
> **Goal (ADD §13):** One investigation flow across layers.
> **Exit test (ADD §13):** Another developer can reproduce a published diagnosis from the report and pinned artifacts.

## 1. Decisions (confirmed this session)

| # | Decision | Choice |
|---|---|---|
| D1 | Report format | **JSON plus Markdown.** The JSON report is versioned (`report_version` 0.1.x), and every claim in it carries IDs and hashes. The Markdown file is rendered only from that JSON, so the two cannot disagree. No new dependency |
| D2 | Who writes findings | **Templates plus researcher notes.** The system writes findings only from fixed templates over stored evidence, and generates no prose. Researcher notes are always `inferred` and attributed to their author |
| D3 | Access control | **Loopback guard plus an optional token.** The API refuses to start on a non-loopback address unless `BLACKBOX_API_TOKEN` is set. When it is set, every `/v1` call needs `Authorization: Bearer …`. No accounts |

Recorded as **ADR-014**.

## 2. Scope

**In scope (ADD §13 Phase 6)**

1. Findings with typed evidence links (the ADD §5.3 tables `findings` and `finding_evidence`).
2. An immutable, checksummed report for a run that covers its trace, retrieval, invocations, measurements, features and the case's experiments. It is exported as JSON plus Markdown.
3. A `reproduce` command that re-runs every experiment in a report on an empty database and compares the results within the stated tolerances.
4. An evidence graph in the dashboard. Its edges are solid only for intervention results that carry an experiment ID; observed edges are thin, and inferred edges are dashed (ADD §2.1).
5. One investigation page that links run → invocation → token/layer → feature → experiment → report.
6. Access control at the deployment boundary (D3).

**Out of scope**

- User accounts and roles (ADD §10.3). Those come later, if there is ever more than one user.
- PDF export.
- Generated narrative or "explanations".
- Notebook export/import (still deferred, ADR-013).
- Evaluation against baselines, which is Phase 7.

## 3. Findings (templated, never free text from the system)

| Template | Evidence class | Source | Example claim |
|---|---|---|---|
| `retrieval.version` | observed | retrieval + document | "Retrieval returned plan_delta version 1, superseded on 2026-09-01." |
| `answer.correctness` | observed | run, invocation, fixture ground truth | "The answer does not match the expected '800 units'; it matches neither cap." |
| `capture.activation` | measured | measurement, artifact | "Layer 3 residual at the final prompt token: L2 norm 10.85 (checksum verified)." |
| `features.top` | measured | SAE encoding | "SAE layer 3 top features at the final prompt token: 28204, 16276, 7645 …" |
| `features.label` | inferred | annotation (`unverified`) | "Feature 14430 is a candidate for ' cap' (5 fixture contexts, unverified)." |
| `experiment.effect` | intervened | experiment attempt and trials | "Patching layer 0 at first_divergent changed M by +0.194 (sham 0, random site +0.004, controls passed)." |
| `experiment.control_failed` | intervened | attempt | "The sham control moved M by … : this effect is not reportable." |
| `note` | inferred | researcher | Free text, attributed as `author: <name>`, always labelled as interpretation |

- **Caveats:** every finding has a `caveats` list filled from fixed rules:
  - teacher-forced replay is approximate
  - labels come from a corpus of 60 prompts
  - effects hold for one model and one case
  - recovery is withheld when the gap is small
  - excluded cases are listed by ID
- **Linked evidence:** a finding can only be stored with evidence links, and each link must point to a row that exists (§5).
- **Notes are never rewritten:** a note is stored once and never edited. A correction is a new note.

## 4. Report (immutable once exported)

`POST /v1/reports {run_id}` collects the run and every completed experiment for its case and question wording. It writes the report as two artifacts and returns `report_id`.

The JSON report contains:

- **Pinned identities:**
  - `report_version`
  - `generated_at`
  - `code_commit` (from `git rev-parse HEAD`, or `"unknown"`)
  - the fixture manifest hash
  - model and SAE revisions
  - the tokenizer revision
- **For the run:** IDs and hashes for the run, trace, invocations and retrieved document versions.
- **Measurements and features:** each with its artifact hash and verification status at export time.
- **Experiments:** each manifest with its hash, and the attempt used together with its summary, trial count and result artifact hash.
- **Findings:** each with its evidence class, claim, caveats and evidence links.
- **Missing data:** what was *not* available, for example:
  - "no token IDs (run did not opt in)"
  - "no SAE encoding for this measurement"
  - "case_0008 excluded by METRIC_TOKENS_INVALID"
  - "experiment X failed: OUT_OF_MEMORY"
- **Limitations:** fixed text, plus the caveats that apply.

**Integrity and access:**

- The report stores its own hash, and both files are checksummed artifacts.
- `GET /v1/reports/{id}` returns the JSON, `GET /v1/reports/{id}/markdown` the Markdown, and `GET /v1/reports` lists them.
- Report files are the only artifacts the API serves as content. That is deliberate: they contain no prompt text beyond what the run opted in to store.
- A report on a run without content opt-in contains hashes only.

## 5. Data model (migration `0006_findings_reports`)

```text
findings          (id PK, run_id FK, template, evidence_class CHECK(observed|measured|
                   inferred|intervened), claim, caveats_json, author NULL, created_at)
finding_evidence  (finding_id FK, evidence_type CHECK(run|invocation|document|measurement|
                   encoding|annotation|experiment|attempt|artifact), evidence_id,
                   PRIMARY KEY(finding_id, evidence_type, evidence_id))
reports           (id PK, run_id FK, report_version, json_artifact_id FK artifacts,
                   markdown_artifact_id FK artifacts, report_sha256, created_at)
```

- `finding_evidence` checks membership at write time: each `evidence_id` must exist in its table. This is the "typed mapping / enforce membership" from ADD §5.3.
- Templated findings are derived again on every report and stored with that report's ID through `finding_evidence` type `report`. Earlier findings are never changed.
- Researcher notes persist on their own and are included in later reports.

## 6. Reproduction (the exit test)

`python -m experiment_worker reproduce <report.json>` does the following:

1. Verify the report's own hash, the fixture manifest hash, and the model and SAE revisions. Any mismatch is a refusal, not a warning.
2. On a fresh database (`--database` defaults to a temporary file), submit every experiment manifest exactly as stored. A manifest is refused if it no longer resolves to the same hash.
3. Run the experiments and compare each `delta_patch`, `sham_delta_max_abs` and random-site value within the tolerances the report states (1e-6 for deterministic CPU values).
4. Print a per-experiment table of the reported value, the reproduced value and match or MISMATCH, and exit 1 on any mismatch.

Captures and SAE features are reproduced the same way, from stored token IDs if the run opted in. When the run did not opt in, the report says reproduction of those is unavailable.

## 7. Access control (`apps/api`)

- **Startup guard:** `app_from_env` reads the host the server binds to from `BLACKBOX_BIND_HOST` (default `127.0.0.1`). If that host is not loopback and `BLACKBOX_API_TOKEN` is unset, it refuses to start. The runbook passes the same host to uvicorn.
- **Token check:** when the token is set, a middleware requires `Authorization: Bearer <token>` on every `/v1` route except `/v1/health`. It compares with `hmac.compare_digest`. A missing or wrong token gets 401 `UNAUTHORIZED` in the standard error shape, and the token is never logged.
- **Dashboard:** it reads the token from the dev proxy's environment and never stores it in the browser.

## 8. Dashboard

- **Investigation page** (`?run=<id>`, extended): a new **Evidence graph** section, drawn in inline SVG with fixed columns (run → document version / invocation → measurement → feature → experiment). The legend states the edge style for each evidence class. A node that was not captured is drawn as "not captured", never omitted.
- **Token/layer navigation:** clicking a cell in the existing grid selects that measurement for the feature table. A **Findings** list shows each evidence badge and its caveats, plus an "Add note" form that posts an attributed, `inferred` note.
- **Reports:** an **Export report** button calls `POST /v1/reports` and links the JSON and Markdown downloads. A report list shows previous exports with their hashes.

## 9. Build order (one commit each, no co-author trailer)

| # | Commit | Acceptance check |
|---|---|---|
| 1 | `docs(adr): ADR-014 reports, findings, access` | Reviewed |
| 2 | `feat(store): migration 0006` | Up/down, FK and membership tests |
| 3 | `feat(reporting): templated findings` | `packages/reporting/findings.py` is pure. Every template is tested, including the missing-data and control-failure paths. No finding exists without evidence |
| 4 | `feat(reporting): report builder + Markdown renderer` | JSON schema snapshot. The Markdown is rendered only from the JSON. The hash is stable; a tampered report is detected |
| 5 | `feat(api): findings, notes, reports` | `GET /v1/runs/{id}/findings`, `POST /v1/runs/{id}/notes`, `POST /v1/reports`, `GET /v1/reports[/{id}[/markdown]]`. Contract tests and the OpenAPI snapshot |
| 6 | `feat(api): loopback guard and bearer token` | Tests for: start refused on 0.0.0.0 without a token, 401 without or with a wrong token, health still open, no token in logs |
| 7 | `feat(worker): reproduce from report` | Stub test: match, mismatch and a tampered report are all detected |
| 8 | `feat(dashboard): evidence graph, findings, export` | Lint, typecheck, build; browser walkthrough |
| 9 | `docs(runbook): phase 6` + exit test | `tests/e2e/test_phase6_exit.py` (neural): real run, capture with SAE, two experiments, export, then reproduce on an empty database, with every value matching. Fresh-clone run-through. Tag `v0.6-debugger`; push only when you say so |

## 10. Risks

| Risk | Mitigation |
|---|---|
| A report reads as a confident diagnosis | Templates only, evidence class on every line, caveats and missing-data sections always present, and causal wording only for `intervened` findings with controls |
| A researcher note is mistaken for system evidence | Notes are always `inferred`, attributed, and shown in a separate list |
| A report drifts from the stored evidence | The JSON is the single source, the Markdown is rendered from it, both are checksummed, and `reproduce` re-checks everything |
| The token leaks | Environment-only, constant-time comparison, never logged, never sent to the browser |
| `code_commit` is unknown outside git | Recorded as `"unknown"` and listed under missing data |
