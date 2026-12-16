import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { ExperimentPage } from "./ExperimentPage";
import { RunPage } from "./RunPage";
import { SweepPage } from "./SweepPage";
import "./styles.css";

const query = new URLSearchParams(location.search);
const experimentId = query.get("experiment");
const sweepCase = query.get("sweep");

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    {experimentId ? (
      <ExperimentPage experimentId={experimentId} />
    ) : sweepCase ? (
      <SweepPage caseId={sweepCase} />
    ) : (
      <RunPage runId={query.get("run")} />
    )}
  </StrictMode>,
);
