/** `useEventStream`: a native `EventSource` with named events, `Last-Event-ID` resume and reconnect state. */
import { useEffect, useRef, useState } from "react";

import { API_PREFIX } from "./client";

export type StreamState = "idle" | "connecting" | "open" | "reconnecting" | "ended";

export interface StreamEvent {
  type: string;
  id: string;
  data: unknown;
}

export const JOB_EVENT_TYPES = [
  "job_status",
  "stage_started",
  "stage_finished",
  "progress",
  "log",
  "log_dropped",
  "resources",
  "import_status",
] as const;

interface Options {
  /** Path under `/api/v1`, e.g. `/jobs/job_x/events`. Null keeps the stream closed. */
  path: string | null;
  onEvent: (event: StreamEvent) => void;
  types?: readonly string[];
  /** Delay before reopening after an error (ms). */
  retryMs?: number;
  /** Factory, so tests can supply a fake. */
  create?: (url: string) => EventSource;
}

function parse(raw: string): unknown {
  try {
    return JSON.parse(raw);
  } catch {
    return raw;
  }
}

/**
 * Subscribe to a job (or import) event stream.
 *
 * While the browser keeps the `EventSource` alive it reconnects by itself and sends
 * `Last-Event-ID`. When it gives up (readyState CLOSED) we open a new one after a pause;
 * a new `EventSource` cannot send that header, so the server replays from the start and
 * events with an id we already handled are skipped here.
 */
export function useEventStream({ path, onEvent, types = JOB_EVENT_TYPES, retryMs = 1500, create }: Options): StreamState {
  const [state, setState] = useState<StreamState>(path ? "connecting" : "idle");
  const handler = useRef(onEvent);
  handler.current = onEvent;
  const factory = useRef(create);
  factory.current = create;
  const typeKey = types.join(",");
  const lastId = useRef(0);

  useEffect(() => {
    if (!path) {
      setState("idle");
      return undefined;
    }
    lastId.current = 0;
    let source: EventSource | null = null;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let closed = false;
    let everOpened = false;
    const url = `${API_PREFIX}${path}`;

    const open = () => {
      setState(everOpened ? "reconnecting" : "connecting");
      source = factory.current ? factory.current(url) : new EventSource(url);
      source.onopen = () => {
        everOpened = true;
        setState("open");
      };
      source.onerror = () => {
        if (closed || !source) return;
        if (source.readyState === 2) {
          // Closed by the browser: reopen ourselves after a pause.
          setState("reconnecting");
          timer = setTimeout(open, retryMs);
        } else {
          setState("reconnecting");
        }
      };
      for (const type of typeKey.split(",")) {
        source.addEventListener(type, (e) => {
          const message = e as MessageEvent<string>;
          const id = Number(message.lastEventId);
          if (Number.isFinite(id) && id > 0) {
            if (id <= lastId.current) return;
            lastId.current = id;
          }
          handler.current({ type, id: message.lastEventId, data: parse(message.data) });
        });
      }
      source.addEventListener("end", () => {
        closed = true;
        source?.close();
        setState("ended");
      });
    };

    open();
    return () => {
      closed = true;
      if (timer) clearTimeout(timer);
      source?.close();
    };
  }, [path, typeKey, retryMs]);

  return state;
}
