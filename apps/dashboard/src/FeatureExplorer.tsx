import { useEffect, useState, type FormEvent } from "react";
import { ApiRequestError, fetchComparison, fetchFeatures, fetchMeasurements, fetchRun } from "./api";
import type { AnnotationOut, FeatureComparisonOut, FeatureSetOut, MeasurementOut } from "./types";

type Loaded<T> =
  | { kind: "idle" }
  | { kind: "loading" }
  | { kind: "ready"; data: T }
  | { kind: "failed"; message: string };

const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

function Label({ annotation }: { annotation: AnnotationOut | null }) {
  if (!annotation) return <>no candidate label</>;
  return (
    <>
      <span className="badge">
        inferred · {annotation.status}
      </span>{" "}
      {annotation.label} ({annotation.evidence.length} fixture contexts)
    </>
  );
}

const describe = (m: MeasurementOut) =>
  `${m.hook_name} at position ${m.token_position}${m.final_prompt_token ? " (final prompt token)" : ""}`;

// SAE features of one activation: values are measured, labels are inferred and unverified.
export function FeatureExplorer({ activations }: { activations: MeasurementOut[] }) {
  const preferred = activations.find((m) => m.final_prompt_token) ?? activations[0];
  const [selectedId, setSelectedId] = useState(preferred.id);
  const [state, setState] = useState<{ id: string; result: Loaded<FeatureSetOut> }>({
    id: preferred.id,
    result: { kind: "loading" },
  });
  const selected = activations.find((m) => m.id === selectedId) ?? preferred;

  useEffect(() => {
    const controller = new AbortController();
    fetchFeatures(selectedId, controller.signal).then(
      (data) => setState({ id: selectedId, result: { kind: "ready", data } }),
      (err: unknown) => {
        if (controller.signal.aborted) return;
        const text =
          err instanceof ApiRequestError && err.code === "ENCODING_NOT_FOUND"
            ? 'No SAE features were captured for this activation. Queue a capture with "sae": true.'
            : message(err);
        setState({ id: selectedId, result: { kind: "failed", message: text } });
      },
    );
    return () => controller.abort();
  }, [selectedId]);

  const result: Loaded<FeatureSetOut> = state.id === selectedId ? state.result : { kind: "loading" };

  return (
    <>
      <h4>SAE features</h4>
      <label>
        Activation{" "}
        <select value={selectedId} onChange={(e) => setSelectedId(e.target.value)}>
          {activations.map((m) => (
            <option key={m.id} value={m.id}>
              {describe(m)}
            </option>
          ))}
        </select>
      </label>
      {result.kind === "loading" && <p role="status">Loading features…</p>}
      {result.kind === "failed" && <p role="alert">{result.message}</p>}
      {result.kind === "ready" && (
        <>
          <p>
            SAE {result.data.sae_release} at <code>{result.data.sae_revision.slice(0, 12)}</code>,
            layer {result.data.layer}, top {result.data.k}. Relative reconstruction error{" "}
            {result.data.relative_error.toFixed(3)}.
          </p>
          <table>
            <caption>Features (values are measured; labels are candidates)</caption>
            <thead>
              <tr>
                <th scope="col">Feature</th>
                <th scope="col">Value</th>
                <th scope="col">Candidate label</th>
              </tr>
            </thead>
            <tbody>
              {result.data.features.map((f) => (
                <tr key={f.feature_id}>
                  <th scope="row">{f.feature_id}</th>
                  <td>{f.value.toFixed(2)}</td>
                  <td>
                    <Label annotation={f.annotation} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {selected.final_prompt_token ? (
            <Compare key={selected.id} measurement={selected} />
          ) : (
            <p>Comparison needs the final prompt token: other positions are not aligned across runs.</p>
          )}
        </>
      )}
    </>
  );
}

// Find the same hook at the other run's final prompt token, then let the API compare.
async function compareWithRun(measurement: MeasurementOut, runId: string, signal: AbortSignal) {
  const run = await fetchRun(runId, signal);
  for (const invocation of run.invocations) {
    const match = (await fetchMeasurements(invocation.id, signal)).find(
      (m) => m.kind === "activation" && m.hook_name === measurement.hook_name && m.final_prompt_token,
    );
    if (match) return fetchComparison(measurement.id, match.id, signal);
  }
  throw new Error(`That run has no ${measurement.hook_name} capture at its final prompt token.`);
}

function Compare({ measurement }: { measurement: MeasurementOut }) {
  const [runId, setRunId] = useState("");
  const [state, setState] = useState<Loaded<FeatureComparisonOut>>({ kind: "idle" });

  const submit = (event: FormEvent) => {
    event.preventDefault();
    setState({ kind: "loading" });
    compareWithRun(measurement, runId.trim(), new AbortController().signal).then(
      (data) => setState({ kind: "ready", data }),
      (err: unknown) => setState({ kind: "failed", message: message(err) }),
    );
  };

  return (
    <>
      <h4>Compare with another run</h4>
      <form onSubmit={submit}>
        <label>
          Run ID <input value={runId} onChange={(e) => setRunId(e.target.value)} required />
        </label>{" "}
        <button type="submit">Compare</button>
      </form>
      {state.kind === "loading" && <p role="status">Comparing…</p>}
      {state.kind === "failed" && <p role="alert">✖ {state.message}</p>}
      {state.kind === "ready" && <ComparisonTable comparison={state.data} />}
    </>
  );
}

function ComparisonTable({ comparison }: { comparison: FeatureComparisonOut }) {
  const side = (s: FeatureComparisonOut["a"]) =>
    `${s.case_id}, retrieval fault ${s.retrieval_fault}, wording ${s.question_variant}`;
  const rows = [
    ...comparison.shared.map((f) => ({ ...f, where: "both" })),
    ...comparison.only_a.map((f) => ({ ...f, value_a: f.value, value_b: null, where: "this run" })),
    ...comparison.only_b.map((f) => ({ ...f, value_a: null, value_b: f.value, where: "other run" })),
  ];
  return (
    <>
      <p>
        <span className="badge">measured</span> This run: {side(comparison.a)}. Other run:{" "}
        {side(comparison.b)}. Feature overlap (Jaccard) {comparison.jaccard.toFixed(2)}.
      </p>
      <table>
        <caption>Differences at the final prompt token. A difference is not a cause.</caption>
        <thead>
          <tr>
            <th scope="col">Feature</th>
            <th scope="col">In</th>
            <th scope="col">This run</th>
            <th scope="col">Other run</th>
            <th scope="col">Candidate label</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.feature_id}>
              <th scope="row">{r.feature_id}</th>
              <td>{r.where}</td>
              <td>{r.value_a === null ? "not in top-k" : r.value_a.toFixed(2)}</td>
              <td>{r.value_b === null ? "not in top-k" : r.value_b.toFixed(2)}</td>
              <td>
                <Label annotation={r.annotation} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  );
}
