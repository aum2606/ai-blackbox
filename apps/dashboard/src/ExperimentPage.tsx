import { useEffect, useState } from "react";
import { ApiRequestError, fetchExperiment, fetchResults } from "./api";
import { EffectChart } from "./EffectChart";
import type { ExperimentOut, ResultsOut } from "./types";

type State =
  | { kind: "loading" }
  | { kind: "ready"; experiment: ExperimentOut; results: ResultsOut | null }
  | { kind: "failed"; message: string };

const CONDITIONS = {
  clean: "A: clean baseline (current document)",
  corrupt: "B: corrupt baseline (superseded document)",
  patch: "D: clean residual patched into the stale run",
  sham: "E: sham patch (stale residual into itself)",
  random_site: "F: clean residual at a random aligned position",
} as const;

const mean = (values: number[]) => values.reduce((a, b) => a + b, 0) / values.length;
export const signed = (value: number) => `${value >= 0 ? "+" : ""}${value.toFixed(3)}`;

function Results({ results }: { results: ResultsOut }) {
  const { summary } = results;
  return (
    <section>
      <h2>
        Results <span className="badge">intervened</span>
      </h2>
      <p>{results.claim}</p>
      <p role={summary.controls_passed ? undefined : "alert"}>
        <strong>{summary.controls_passed ? "✔ Controls passed" : "✖ Control failed"}</strong>
        {summary.control_failures.map((failure) => ` · ${failure}`)}
      </p>
      <EffectChart summary={summary} />
      <table>
        <caption>Mean over {summary.repeats} repeats. M = logit(current cap) − logit(stale cap)</caption>
        <thead>
          <tr>
            <th scope="col">Condition</th>
            <th scope="col">M</th>
            <th scope="col">M − corrupt</th>
          </tr>
        </thead>
        <tbody>
          {(Object.keys(CONDITIONS) as (keyof typeof CONDITIONS)[]).map((condition) => {
            const m = mean(results.trials.filter((t) => t.condition === condition).map((t) => t.metric));
            return (
              <tr key={condition}>
                <th scope="row">{CONDITIONS[condition]}</th>
                <td>{m.toFixed(3)}</td>
                <td>{signed(m - summary.m_corrupt)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p>
        Recovery of the clean − corrupt gap:{" "}
        {summary.recovery === null
          ? `not reported (${summary.recovery_reason ?? "gap too small"})`
          : `${(summary.recovery * 100).toFixed(1)}%`}
      </p>
    </section>
  );
}

export function ExperimentPage({ experimentId }: { experimentId: string }) {
  const [state, setState] = useState<State>({ kind: "loading" });

  useEffect(() => {
    const controller = new AbortController();
    fetchExperiment(experimentId, controller.signal)
      .then(async (experiment) => {
        const done = experiment.attempts.some((a) => a.status === "completed");
        const results = done ? await fetchResults(experimentId, controller.signal) : null;
        setState({ kind: "ready", experiment, results });
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        const notFound = err instanceof ApiRequestError && err.code === "EXPERIMENT_NOT_FOUND";
        const detail = err instanceof Error ? err.message : String(err);
        setState({ kind: "failed", message: notFound ? "Experiment not found." : detail });
      });
    return () => controller.abort();
  }, [experimentId]);

  if (state.kind === "loading") return <main><p role="status">Loading experiment…</p></main>;
  if (state.kind === "failed") return <main><p role="alert">{state.message}</p></main>;

  const { experiment, results } = state;
  const { manifest } = experiment;
  return (
    <main>
      <h1>AI Black Box Lab: experiment</h1>
      <p>
        <code>{experiment.id}</code> · status <strong>{experiment.status}</strong> ·{" "}
        <a href={`?sweep=${manifest.case_id}`}>all experiments for {manifest.case_id}</a>
      </p>
      <section>
        <h2>Manifest</h2>
        <dl>
          <dt>Case</dt>
          <dd>{manifest.case_id}, question wording {manifest.question_variant}</dd>
          <dt>Intervention</dt>
          <dd>patch layer {manifest.intervention.layer} at {manifest.intervention.site}</dd>
          <dt>Model</dt>
          <dd>{manifest.model.model_id} at <code>{manifest.model.revision.slice(0, 12)}</code></dd>
          <dt>Repeats / seed</dt>
          <dd>{manifest.repeats} / {manifest.seed_policy.base_seed}</dd>
          <dt>Manifest hash</dt>
          <dd><code>{experiment.manifest_sha256}</code></dd>
        </dl>
      </section>
      <section>
        <h2>Attempts</h2>
        <ul>
          {experiment.attempts.map((a) => (
            <li key={a.id}>
              Attempt {a.attempt_number}: {a.status}
              {a.error_type ? ` (${a.error_type})` : ""}
            </li>
          ))}
        </ul>
      </section>
      {results ? (
        <Results results={results} />
      ) : (
        <p>
          No results yet (not run). Run <code>python -m experiment_worker</code> to take a queued
          experiment.
        </p>
      )}
    </main>
  );
}
