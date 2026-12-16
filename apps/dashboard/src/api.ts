import type {
  ApiErrorBody,
  ArtifactOut,
  CaptureJobOut,
  ExperimentOut,
  FeatureComparisonOut,
  FeatureSetOut,
  MeasurementOut,
  ResultsOut,
  RunOut,
} from "./types";

export class ApiRequestError extends Error {
  constructor(
    readonly code: string,
    message: string,
  ) {
    super(message);
  }
}

async function getJson<T>(path: string, signal: AbortSignal): Promise<T> {
  const response = await fetch(path, { signal });
  if (response.ok) return (await response.json()) as T;
  let body: ApiErrorBody | null = null;
  try {
    body = (await response.json()) as ApiErrorBody;
  } catch {
    // Not our API's error shape (for example the proxy target is down).
  }
  throw new ApiRequestError(
    body?.error.code ?? "UNREACHABLE",
    body?.error.message ?? `Request failed with HTTP ${response.status}`,
  );
}

export const fetchRun = (runId: string, signal: AbortSignal) =>
  getJson<RunOut>(`/v1/runs/${encodeURIComponent(runId)}`, signal);

export const fetchArtifact = (artifactId: string, signal: AbortSignal) =>
  getJson<ArtifactOut>(`/v1/artifacts/${encodeURIComponent(artifactId)}`, signal);

export const fetchMeasurements = (invocationId: string, signal: AbortSignal) =>
  getJson<MeasurementOut[]>(`/v1/invocations/${encodeURIComponent(invocationId)}/measurements`, signal);

export const fetchCapture = (jobId: string, signal: AbortSignal) =>
  getJson<CaptureJobOut>(`/v1/captures/${encodeURIComponent(jobId)}`, signal);

export const fetchFeatures = (measurementId: string, signal: AbortSignal) =>
  getJson<FeatureSetOut>(`/v1/measurements/${encodeURIComponent(measurementId)}/features`, signal);

export const fetchComparison = (a: string, b: string, signal: AbortSignal) =>
  getJson<FeatureComparisonOut>(
    `/v1/feature-comparisons?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`,
    signal,
  );

export const fetchExperiment = (id: string, signal: AbortSignal) =>
  getJson<ExperimentOut>(`/v1/experiments/${encodeURIComponent(id)}`, signal);

export const fetchExperiments = (caseId: string, signal: AbortSignal) =>
  getJson<ExperimentOut[]>(`/v1/experiments?case_id=${encodeURIComponent(caseId)}`, signal);

export const fetchResults = (id: string, signal: AbortSignal) =>
  getJson<ResultsOut>(`/v1/experiments/${encodeURIComponent(id)}/results`, signal);
