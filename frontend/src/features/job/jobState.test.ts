import type { StreamEvent } from "../../api/sse";
import { initialJobLive, MAX_TAIL, reduceJobEvent } from "./jobState";

const ev = (type: string, data: unknown, id = 1): StreamEvent => ({ type, id: String(id), data });

describe("reduceJobEvent", () => {
  it("tracks stage start, progress and finish", () => {
    let s = initialJobLive();
    s = reduceJobEvent(s, ev("job_status", { status: "running" }));
    s = reduceJobEvent(s, ev("stage_started", { stage: "detect", items_in: 10 }));
    s = reduceJobEvent(s, ev("progress", { stage: "detect", done: 4, total: 10, eta_s: 12 }));
    expect(s.stages.detect).toEqual({ state: "running", done: 4, total: 10 });
    expect(s.etaS).toBe(12);
    s = reduceJobEvent(s, ev("stage_finished", { stage: "detect" }));
    expect(s.stages.detect).toMatchObject({ state: "done", done: 10 });
  });

  it("marks the running stage failed when the job fails, and all done on completion", () => {
    let s = reduceJobEvent(initialJobLive(), ev("stage_started", { stage: "detect", items_in: 2 }));
    s = reduceJobEvent(s, ev("job_status", { status: "failed", error_code: "roboflow_key_missing" }));
    expect(s.stages.detect?.state).toBe("failed");
    expect(s.errorCode).toBe("roboflow_key_missing");
    const done = reduceJobEvent(initialJobLive(), ev("job_status", { status: "completed" }));
    expect(Object.values(done.stages).every((x) => x.state === "done")).toBe(true);
  });

  it("keeps only the newest log lines", () => {
    let s = initialJobLive();
    for (let i = 0; i < MAX_TAIL + 20; i += 1) {
      s = reduceJobEvent(s, ev("log", { job_id: "j", seq: i, message: `m${i}`, level: "info", tag: "#a", ts: "" }, i));
    }
    expect(s.logs).toHaveLength(MAX_TAIL);
    expect(s.logs.at(-1)?.message).toBe(`m${MAX_TAIL + 19}`);
  });

  it("resets stages when a retry queues the job again", () => {
    let s = reduceJobEvent(initialJobLive(), ev("stage_started", { stage: "detect", items_in: 2 }));
    s = reduceJobEvent(s, ev("job_status", { status: "queued" }));
    expect(s.stages.detect?.state).toBe("pending");
  });
});
