import type {
  AnalyzeRequest,
  AnalyzeResponse,
  SegmentDetail,
  SegmentSummary,
  TrainProgress,
  TrainRequest,
  TrainStatusResponse,
  TrainTaskResponse,
} from "./types";

interface FastAPIError {
  detail?: unknown;
}
function readableDetail(detail: unknown): string | null {
  if (typeof detail === "string") return detail;

  if (Array.isArray(detail)) {
    const messages = detail
      .map((item) => readableDetail(item))
      .filter((item): item is string => Boolean(item));
    return messages.length > 0 ? messages.join("; ") : null;
  }

  if (detail && typeof detail === "object") {
    const message = (detail as { msg?: unknown }).msg;
    if (typeof message === "string") return message;
    return JSON.stringify(detail);
  }

  return null;
}

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export async function request<T>(
  path: string,
  init: RequestInit = {},
  signal?: AbortSignal,
): Promise<T> {
  const response = await fetch(path, { ...init, signal });
  const payload = (await response.json()) as T | FastAPIError;

  if (!response.ok) {
    const errorDetail = (payload as FastAPIError).detail;
    const detail =
      readableDetail(errorDetail) ?? `Richiesta non riuscita (${response.status})`;
    throw new ApiError(response.status, detail);
  }

  return payload as T;
}

export function listSegments(signal?: AbortSignal): Promise<SegmentSummary[]> {
  return request<SegmentSummary[]>("/api/dataset/segments", {}, signal);
}

export function getSegment(
  segmentId: string,
  signal?: AbortSignal,
): Promise<SegmentDetail> {
  return request<SegmentDetail>(
    `/api/dataset/segments/${encodeURIComponent(segmentId)}`,
    {},
    signal,
  );
}

export function startTraining(
  body: TrainRequest,
  signal?: AbortSignal,
): Promise<TrainTaskResponse> {
  return request<TrainTaskResponse>(
    "/api/models/train",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    },
    signal,
  );
}

export function getTrainingStatus(
  taskId: string,
  signal?: AbortSignal,
): Promise<TrainStatusResponse> {
  return request<TrainStatusResponse>(
    `/api/models/train/${encodeURIComponent(taskId)}`,
    {},
    signal,
  );
}

export type { TrainProgress };

export function analyzeSegment(
  body: AnalyzeRequest,
  signal?: AbortSignal,
): Promise<AnalyzeResponse> {
  return request<AnalyzeResponse>(
    "/api/models/analyze",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    },
    signal,
  );
}
