import { useEffect, useState } from "react";
import { fetchExperiments, fetchMeasurements } from "./api";
import type { ExperimentOut, FindingsOut, MeasurementOut, RunOut } from "./types";

type Measured = MeasurementOut & { invocation: string }; // the invocation it was listed under
type Kind = "observed" | "measured" | "inferred" | "intervened";
type Node = { id: string; column: number; title: string; detail: string };
type Edge = { from: string; to: string; kind: Kind };

const COLUMN = 190;
const NODE_W = 165;
const NODE_H = 40;
const ROW = 52;
const HEADINGS = ["Run", "Document, model call, experiment", "Measurement", "Candidate feature"];
const DASH: Record<Kind, string | undefined> = { observed: undefined, measured: undefined, inferred: "5 4", intervened: undefined };

function build(run: RunOut, measurements: Measured[], experiments: ExperimentOut[], data: FindingsOut) {
  const nodes: Node[] = [{ id: "run", column: 0, title: run.case_id, detail: run.retrieval_fault }];
  const edges: Edge[] = [];
  for (const { document } of run.retrievals) {
    nodes.push({ id: document.id, column: 1, title: `document v${document.version}`, detail: document.valid_to ? "superseded" : "current" });
    edges.push({ from: "run", to: document.id, kind: "observed" });
  }
  for (const inv of run.invocations) {
    nodes.push({ id: inv.id, column: 1, title: "model call", detail: inv.model_id.split("/").pop() ?? inv.model_id });
    edges.push({ from: "run", to: inv.id, kind: "observed" });
  }
  const activations = measurements.filter((m) => m.kind === "activation");
  for (const m of activations) {
    nodes.push({ id: m.id, column: 2, title: `layer ${m.layer}, pos ${m.token_position}`, detail: `L2 ${m.summary.l2_norm.toFixed(2)}` });
    edges.push({ from: m.invocation, to: m.id, kind: "measured" });
  }
  if (activations.length === 0) {
    nodes.push({ id: "none", column: 2, title: "not captured", detail: "no activations" });
  }
  // features.top links an encoding to its measurement; features.label links a label to an encoding.
  const measurementOf = new Map<string, string>();
  for (const f of data.findings.filter((x) => x.template === "features.top")) {
    const encoding = f.evidence.find((e) => e.type === "encoding")?.id;
    const measurement = f.evidence.find((e) => e.type === "measurement")?.id;
    if (encoding && measurement) measurementOf.set(encoding, measurement);
  }
  for (const f of data.findings.filter((x) => x.template === "features.label")) {
    const annotation = f.evidence.find((e) => e.type === "annotation")?.id;
    const parent = measurementOf.get(f.evidence.find((e) => e.type === "encoding")?.id ?? "");
    if (!annotation || !parent) continue;
    const id = `${parent}:${annotation}`;
    nodes.push({ id, column: 3, title: f.claim.split(" ").slice(0, 2).join(" "), detail: "label, unverified" });
    edges.push({ from: parent, to: id, kind: "inferred" });
  }
  for (const x of experiments.filter((e) => e.manifest.question_variant === run.question_variant)) {
    const summary = [...x.attempts].reverse().find((a) => a.summary)?.summary;
    const { layer, site } = x.manifest.intervention;
    const change = summary && `Δ ${summary.delta_patch >= 0 ? "+" : ""}${summary.delta_patch.toFixed(3)}`;
    const detail = summary
      ? `${change}, ${summary.controls_passed ? "controls passed" : "control FAILED"}`
      : x.status;
    nodes.push({ id: x.id, column: 1, title: `patch L${layer} ${site}`, detail });
    edges.push({ from: "run", to: x.id, kind: summary ? "intervened" : "observed" });
  }
  return { nodes, edges };
}

type State = { measurements: Measured[]; experiments: ExperimentOut[] } | null;

export function EvidenceGraph({ run, findings }: { run: RunOut; findings: FindingsOut }) {
  const [state, setState] = useState<State>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([
      Promise.all(
        run.invocations.map(async (i) =>
          (await fetchMeasurements(i.id, controller.signal)).map((m) => ({ ...m, invocation: i.id })),
        ),
      ),
      fetchExperiments(run.case_id, controller.signal),
    ]).then(
      ([measured, experiments]) => setState({ measurements: measured.flat(), experiments }),
      (err: unknown) => {
        if (!controller.signal.aborted) setError(err instanceof Error ? err.message : String(err));
      },
    );
    return () => controller.abort();
  }, [run]);

  if (error) return <p role="alert">✖ Could not draw the graph: {error}</p>;
  if (!state) return <p role="status">Building the evidence graph…</p>;

  const { nodes, edges } = build(run, state.measurements, state.experiments, findings);
  const place = new Map<string, { x: number; y: number }>();
  const used = [0, 0, 0, 0];
  for (const node of nodes) {
    place.set(node.id, { x: node.column * COLUMN, y: 24 + used[node.column]++ * ROW });
  }
  const height = 24 + Math.max(...used) * ROW;
  const width = 3 * COLUMN + NODE_W;

  return (
    <>
      <div style={{ overflowX: "auto" }}>
        <svg width={width} height={height} role="img" aria-label={`Evidence graph with ${nodes.length} items and ${edges.length} links. The findings list below states the same evidence in text.`}
          style={{ fontSize: 11, fill: "currentColor" }}>
          {HEADINGS.map((heading, i) => (
            <text key={heading} x={i * COLUMN} y={12} fontWeight={600}>{heading}</text>
          ))}
          {edges.map((edge) => {
            const a = place.get(edge.from);
            const b = place.get(edge.to);
            if (!a || !b) return null;
            const sameColumn = a.x === b.x;
            const x1 = a.x + NODE_W;
            const y1 = a.y + NODE_H / 2;
            const x2 = sameColumn ? x1 : b.x;
            const y2 = b.y + NODE_H / 2;
            const strong = edge.kind === "intervened";
            return (
              <g key={`${edge.from}-${edge.to}`}>
                <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="currentColor" strokeWidth={strong ? 3 : 1}
                  strokeOpacity={strong ? 1 : 0.5} strokeDasharray={DASH[edge.kind]} />
              </g>
            );
          })}
          {nodes.map((node) => {
            const { x, y } = place.get(node.id)!;
            return (
              <g key={node.id}>
                <rect x={x} y={y} width={NODE_W} height={NODE_H} rx={6} fill="none" stroke="currentColor" strokeOpacity={0.5} />
                <text x={x + 8} y={y + 17} fontWeight={600}>{node.title}</text>
                <text x={x + 8} y={y + 32}>{node.detail}</text>
              </g>
            );
          })}
        </svg>
      </div>
      <p>
        Thick line: an intervention result (with its change Δ). Thin line: observed or measured.
        Dashed line: an unverified label. No line is a proven cause of the answer.
      </p>
    </>
  );
}
