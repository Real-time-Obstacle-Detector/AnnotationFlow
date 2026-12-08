import { act, render, screen } from "@testing-library/react";

import { useJobLive } from "../job/useJobLive";
import { FakeEventSource } from "../../testing/utils";

function Probe() {
  const { live, connection } = useJobLive("job_1", (url) => new FakeEventSource(url) as unknown as EventSource);
  return (
    <div>
      <p data-testid="conn">{connection}</p>
      <p data-testid="lines">{live.logs.map((l) => l.message).join("|")}</p>
      <p data-testid="status">{live.status}</p>
    </div>
  );
}

describe("job event stream", () => {
  beforeEach(() => {
    FakeEventSource.instances = [];
    vi.useFakeTimers();
  });
  afterEach(() => vi.useRealTimers());

  it("shows live lines, reconnects after the browser gives up, and skips replayed events", () => {
    render(<Probe />);
    const first = FakeEventSource.instances[0] as FakeEventSource;
    expect(first.url).toBe("/api/v1/jobs/job_1/events");
    act(() => first.open());
    expect(screen.getByTestId("conn")).toHaveTextContent("open");
    act(() => {
      first.emit("job_status", { status: "running" }, 1);
      first.emit("log", { job_id: "job_1", seq: 1, level: "info", tag: "#a", message: "one", ts: "" }, 2);
    });
    expect(screen.getByTestId("lines")).toHaveTextContent("one");

    act(() => first.fail(true));
    expect(screen.getByTestId("conn")).toHaveTextContent("reconnecting");
    act(() => {
      vi.advanceTimersByTime(2000);
    });
    expect(FakeEventSource.instances).toHaveLength(2);
    const second = FakeEventSource.instances[1] as FakeEventSource;
    act(() => {
      second.open();
      // The server replays from the start on a fresh connection.
      second.emit("log", { job_id: "job_1", seq: 1, level: "info", tag: "#a", message: "one", ts: "" }, 2);
      second.emit("log", { job_id: "job_1", seq: 2, level: "info", tag: "#a", message: "two", ts: "" }, 3);
    });
    expect(screen.getByTestId("lines")).toHaveTextContent("one|two");
    expect(screen.getByTestId("conn")).toHaveTextContent("open");

    act(() => second.emit("end", "end", 0));
    expect(screen.getByTestId("conn")).toHaveTextContent("ended");
  });
});
