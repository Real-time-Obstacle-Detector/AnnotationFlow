/** Pure reducer that turns job SSE events into what the Run tab shows. */
import type { LogRecord } from "../../api/types";
import { STAGES } from "../../api/types";
import type { StreamEvent } from "../../api/sse";

export interface StageProgress {
  state: "pending" | "running" | "done" | "failed";
  done: number;
  total: number;
}

export interface JobLive {
  status: string | null;
  stage: string | null;
  stages: Record<string, StageProgress>;
  logs: LogRecord[];
  dropped: number;
  etaS: number | null;
  errorCode: string | null;
}

export const MAX_TAIL = 300;

export function initialJobLive(): JobLive {
  return {
    status: null,
    stage: null,
    stages: Object.fromEntries(STAGES.map((s) => [s, { state: "pending", done: 0, total: 0 } as StageProgress])),
    logs: [],
    dropped: 0,
    etaS: null,
    errorCode: null,
  };
}

type Payload = Record<string, unknown>;

export function reduceJobEvent(state: JobLive, event: StreamEvent): JobLive {
  const data = (event.data ?? {}) as Payload;
  const stageName = typeof data.stage === "string" ? data.stage : null;
  switch (event.type) {
    case "job_status": {
      const status = String(data.status ?? state.status ?? "");
      const next: JobLive = { ...state, status, errorCode: typeof data.error_code === "string" ? data.error_code : state.errorCode };
      if (status === "queued") return { ...initialJobLive(), status, logs: state.logs };
      if (status === "failed" && state.stage) {
        next.stages = { ...state.stages, [state.stage]: { ...(state.stages[state.stage] as StageProgress), state: "failed" } };
      }
      if (status === "completed") {
        next.stages = Object.fromEntries(Object.entries(state.stages).map(([k, v]) => [k, { ...v, state: "done" as const }]));
      }
      return next;
    }
    case "stage_started": {
      if (!stageName) return state;
      const total = typeof data.items_in === "number" ? data.items_in : 0;
      return { ...state, stage: stageName, stages: { ...state.stages, [stageName]: { state: "running", done: 0, total } } };
    }
    case "stage_finished": {
      if (!stageName) return state;
      const prev = state.stages[stageName] ?? { state: "pending", done: 0, total: 0 };
      return { ...state, stages: { ...state.stages, [stageName]: { ...prev, state: "done", done: prev.total } } };
    }
    case "progress": {
      if (!stageName) return state;
      const done = Number(data.done ?? 0);
      const total = Number(data.total ?? 0);
      const prev = state.stages[stageName];
      return {
        ...state,
        stage: stageName,
        etaS: typeof data.eta_s === "number" ? data.eta_s : state.etaS,
        stages: { ...state.stages, [stageName]: { state: prev?.state === "done" ? "done" : "running", done, total } },
      };
    }
    case "log": {
      const logs = state.logs.length >= MAX_TAIL ? state.logs.slice(state.logs.length - MAX_TAIL + 1) : state.logs.slice();
      logs.push(data as unknown as LogRecord);
      return { ...state, logs };
    }
    case "log_dropped":
      return { ...state, dropped: state.dropped + Number(data.count ?? data.dropped ?? 1) };
    default:
      return state;
  }
}
