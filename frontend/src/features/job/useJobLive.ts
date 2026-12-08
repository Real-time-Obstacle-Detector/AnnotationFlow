/** Subscribes to a job's SSE stream and exposes the reduced state. */
import { useCallback, useEffect, useReducer } from "react";

import { useEventStream } from "../../api/sse";
import type { StreamEvent, StreamState } from "../../api/sse";
import { initialJobLive, reduceJobEvent } from "./jobState";
import type { JobLive } from "./jobState";

type Action = { type: "event"; event: StreamEvent } | { type: "reset" };

export function useJobLive(jobId: string | null, create?: (url: string) => EventSource): { live: JobLive; connection: StreamState } {
  const [live, dispatch] = useReducer(
    (state: JobLive, action: Action) => (action.type === "reset" ? initialJobLive() : reduceJobEvent(state, action.event)),
    undefined,
    initialJobLive,
  );
  useEffect(() => dispatch({ type: "reset" }), [jobId]);
  const onEvent = useCallback((event: StreamEvent) => dispatch({ type: "event", event }), []);
  const connection = useEventStream({ path: jobId ? `/jobs/${jobId}/events` : null, onEvent, create });
  return { live, connection };
}
