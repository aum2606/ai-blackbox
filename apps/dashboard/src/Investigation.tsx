import { useCallback, useEffect, useState, type FormEvent } from "react";
import { createReport, fetchFindings, fetchReports, postNote } from "./api";
import { EvidenceGraph } from "./EvidenceGraph";
import type { Finding, FindingsOut, ReportOut, RunOut } from "./types";

const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

function FindingItem({ finding }: { finding: Finding }) {
  return (
    <li>
      <span className="badge">{finding.evidence_class}</span> {finding.claim}
      {finding.author && ` (author: ${finding.author})`}
      {finding.caveats.map((caveat) => (
        <div key={caveat}>
          <small>Caveat: {caveat}</small>
        </div>
      ))}
    </li>
  );
}

function NoteForm({ runId, onSaved }: { runId: string; onSaved: () => void }) {
  const [author, setAuthor] = useState("");
  const [text, setText] = useState("");
  const [error, setError] = useState<string | null>(null);

  const submit = (event: FormEvent) => {
    event.preventDefault();
    postNote(runId, author, text).then(
      () => {
        setText("");
        setError(null);
        onSaved();
      },
      (err: unknown) => setError(message(err)),
    );
  };

  return (
    <form onSubmit={submit}>
      <p>
        A note is your interpretation: it is stored as <em>inferred</em>, under your name, and cannot be
        edited.
      </p>
      <label>
        Your name <input value={author} onChange={(e) => setAuthor(e.target.value)} required maxLength={100} />
      </label>{" "}
      <label>
        Note <input value={text} onChange={(e) => setText(e.target.value)} required maxLength={2000} size={50} />
      </label>{" "}
      <button type="submit">Add note</button>
      {error && <p role="alert">✖ {error}</p>}
    </form>
  );
}

function Reports({ runId }: { runId: string }) {
  const [reports, setReports] = useState<ReportOut[]>([]);
  const [state, setState] = useState<string | null>(null);
  const [version, setVersion] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    fetchReports(runId, controller.signal).then(setReports, (err: unknown) => {
      if (!controller.signal.aborted) setState(message(err));
    });
    return () => controller.abort();
  }, [runId, version]);

  const exportNow = () => {
    setState("Exporting…");
    createReport(runId).then(
      () => {
        setState(null);
        setVersion((v) => v + 1);
      },
      (err: unknown) => setState(`✖ ${message(err)}`),
    );
  };

  return (
    <>
      <button type="button" onClick={exportNow}>
        Export report
      </button>
      {state && <p role="status">{state}</p>}
      <ul>
        {reports.map((r) => (
          <li key={r.id}>
            {r.created_at} · <a href={`/v1/reports/${r.id}`} download={`${r.id}.json`}>JSON</a> ·{" "}
            <a href={`/v1/reports/${r.id}/markdown`} download={`${r.id}.md`}>Markdown</a> · hash{" "}
            <code>{r.report_sha256.slice(0, 16)}</code>
          </li>
        ))}
      </ul>
    </>
  );
}

// Findings, evidence graph, notes and report export for one run.
export function Investigation({ run }: { run: RunOut }) {
  const [data, setData] = useState<FindingsOut | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [version, setVersion] = useState(0);
  const reload = useCallback(() => setVersion((v) => v + 1), []);

  useEffect(() => {
    const controller = new AbortController();
    fetchFindings(run.run_id, controller.signal).then(setData, (err: unknown) => {
      if (!controller.signal.aborted) setError(message(err));
    });
    return () => controller.abort();
  }, [run.run_id, version]);

  if (error) return <p role="alert">✖ Could not load findings: {error}</p>;
  if (!data) return <p role="status">Loading findings…</p>;

  const system = data.findings.filter((f) => f.template !== "note");
  const notes = data.findings.filter((f) => f.template === "note");

  return (
    <>
      <section>
        <h2>Evidence graph</h2>
        <EvidenceGraph run={run} findings={data} />
      </section>
      <section>
        <h2>Findings</h2>
        <ul>
          {system.map((f, i) => (
            <FindingItem key={i} finding={f} />
          ))}
        </ul>
        <h3>Missing data</h3>
        {data.missing_data.length === 0 ? (
          <p>Nothing recorded as missing.</p>
        ) : (
          <ul>
            {data.missing_data.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        )}
        <h3>Researcher notes</h3>
        <ul>
          {notes.map((f, i) => (
            <FindingItem key={i} finding={f} />
          ))}
        </ul>
        <NoteForm runId={run.run_id} onSaved={reload} />
      </section>
      <section>
        <h2>Report</h2>
        <Reports runId={run.run_id} />
      </section>
    </>
  );
}
