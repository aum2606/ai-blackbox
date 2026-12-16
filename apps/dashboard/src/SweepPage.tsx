import { useEffect, useState } from "react";
import { fetchExperiments } from "./api";
import { signed } from "./ExperimentPage";
import type { ExperimentOut } from "./types";

type State =
  | { kind: "loading" }
  | { kind: "ready"; experiments: ExperimentOut[] }
  | { kind: "failed"; message: string };

const latest = (experiment: ExperimentOut) =>
  [...experiment.attempts].reverse().find((a) => a.summary !== null)?.summary ?? null;

function Cell({ experiment }: { experiment: ExperimentOut }) {
  const summary = latest(experiment);
  return (
    <div>
      <a href={`?experiment=${experiment.id}`}>
        {summary ? `${signed(summary.delta_patch)}${summary.controls_passed ? "" : " ✖ control"}` : experiment.status}
      </a>
    </div>
  );
}

// Every experiment of one case by layer and site. Failed and negative results stay listed.
export function SweepPage({ caseId }: { caseId: string }) {
  const [state, setState] = useState<State>({ kind: "loading" });

  useEffect(() => {
    const controller = new AbortController();
    fetchExperiments(caseId, controller.signal).then(
      (experiments) => setState({ kind: "ready", experiments }),
      (err: unknown) => {
        if (controller.signal.aborted) return;
        setState({ kind: "failed", message: err instanceof Error ? err.message : String(err) });
      },
    );
    return () => controller.abort();
  }, [caseId]);

  if (state.kind === "loading") return <main><p role="status">Loading experiments…</p></main>;
  if (state.kind === "failed") return <main><p role="alert">{state.message}</p></main>;

  const { experiments } = state;
  const sites = [...new Set(experiments.map((e) => e.manifest.intervention.site))];
  const layers = [...new Set(experiments.map((e) => e.manifest.intervention.layer))].sort((a, b) => a - b);

  return (
    <main>
      <h1>AI Black Box Lab: experiments for {caseId}</h1>
      {experiments.length === 0 ? (
        <p>
          No experiments yet. Queue some with{" "}
          <code>python -m experiment_worker sweep --case {caseId}</code>.
        </p>
      ) : (
        <table>
          <caption>
            Change in M = logit(current cap) − logit(stale cap) from patching one site. A change in this
            setup, not a proven cause.
          </caption>
          <thead>
            <tr>
              <th scope="col">Layer</th>
              {sites.map((site) => (
                <th scope="col" key={site}>{site}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {layers.map((layer) => (
              <tr key={layer}>
                <th scope="row">{layer}</th>
                {sites.map((site) => {
                  const cells = experiments.filter(
                    (e) => e.manifest.intervention.layer === layer && e.manifest.intervention.site === site,
                  );
                  return (
                    <td key={site}>
                      {cells.length === 0 ? "not run" : cells.map((e) => <Cell key={e.id} experiment={e} />)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </main>
  );
}
