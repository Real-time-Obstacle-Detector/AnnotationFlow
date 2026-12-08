/** Test helpers: a query client wrapper, a fetch stub and a controllable EventSource. */
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render } from "@testing-library/react";
import type { ReactElement } from "react";

import { WorkspaceProvider } from "../features/shell/workspace";
import type { JobSettings } from "../api/types";

export function renderWithProviders(ui: ReactElement, settings?: Partial<JobSettings>) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: 0 } } });
  return render(
    <QueryClientProvider client={client}>
      <WorkspaceProvider initial={settings}>{ui}</WorkspaceProvider>
    </QueryClientProvider>,
  );
}

export type Route = (url: URL, init: RequestInit) => unknown;

/** Replace `fetch` with a router; unknown paths answer 404 JSON. Returns the call log. */
export function stubFetch(routes: Record<string, Route | unknown>) {
  const calls: { url: string; init: RequestInit }[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: string, init: RequestInit = {}) => {
      calls.push({ url: input, init });
      const url = new URL(input, "http://localhost");
      const handler = routes[url.pathname];
      if (handler === undefined) {
        return new Response(JSON.stringify({ error: { code: "not_found", message: "no route" } }), { status: 404 });
      }
      const body = typeof handler === "function" ? (handler as Route)(url, init) : handler;
      return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } });
    }),
  );
  return calls;
}

type Listener = (event: MessageEvent<string>) => void;

export class FakeEventSource {
  static instances: FakeEventSource[] = [];
  readyState = 0;
  onopen: (() => void) | null = null;
  onerror: (() => void) | null = null;
  private listeners = new Map<string, Listener[]>();

  constructor(readonly url: string) {
    FakeEventSource.instances.push(this);
  }

  addEventListener(type: string, listener: Listener): void {
    this.listeners.set(type, [...(this.listeners.get(type) ?? []), listener]);
  }

  close(): void {
    this.readyState = 2;
  }

  open(): void {
    this.readyState = 1;
    this.onopen?.();
  }

  emit(type: string, data: unknown, id: number): void {
    const event = new MessageEvent(type, { data: JSON.stringify(data), lastEventId: String(id) });
    this.listeners.get(type)?.forEach((l) => l(event));
  }

  fail(closed: boolean): void {
    this.readyState = closed ? 2 : 0;
    this.onerror?.();
  }
}
