import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";

import { App } from "../../App";
import { stubFetch } from "../../testing/utils";

const ready = {
  id: "imp_1",
  kind: "folder",
  name: "street",
  source_label: "folder",
  status: "ready",
  file_count: 12,
  bytes: 2048,
  created_at: "2026-01-01T00:00:00Z",
  finished_at: null,
  report: { files: 12, bytes: 2048, skipped: {}, skipped_samples: [], duplicates_in_import: 0, sources: {}, groups: 0 },
  error: null,
};

describe("App", () => {
  beforeEach(() => localStorage.clear());

  it("renders the shell with Roboflow selected and the three tabs", async () => {
    stubFetch({
      "/api/v1/sources/roboflow/config": { api_url: "x", api_key_set: false, workspace_name: "ws", workflow_id: "wf", use_cache: true, confidence: 0.4 },
      "/api/v1/imports": { items: [ready], page: 1, page_size: 100, total: 1, total_pages: 1 },
    });
    render(<App />);
    expect(screen.getByRole("heading", { name: "Model source" })).toBeInTheDocument();
    expect(screen.getByText("Roboflow online")).toBeInTheDocument();
    for (const name of ["Import", "Run", "Results"]) expect(screen.getByRole("tab", { name })).toBeInTheDocument();
    expect(await screen.findByText("street")).toBeInTheDocument();
    await waitFor(() => expect(screen.getByLabelText("Workspace")).toHaveValue("ws"));
  });

  it("picks an import, then plans and starts a job with the X-AnnotationFlow header", async () => {
    const plan = { valid: true, images_in: 12, stages: [{ name: "detect", items_in: 12, items_out: 12 }], images_out: 12, est_seconds: 30, est_disk_mb: 1, est_ram_mb: 1, warnings: [] };
    const calls = stubFetch({
      "/api/v1/sources/roboflow/config": { api_url: "x", api_key_set: true, workspace_name: "ws", workflow_id: "wf", use_cache: true, confidence: 0.4 },
      "/api/v1/imports": { items: [ready], page: 1, page_size: 100, total: 1, total_pages: 1 },
      "/api/v1/jobs/plan": plan,
      "/api/v1/jobs": { job_id: "job_9", status: "queued" },
      "/api/v1/jobs/job_9": { id: "job_9", status: "queued", attempt: 1, definition: {}, created_at: "now" },
    });
    vi.stubGlobal("EventSource", class { addEventListener() {} close() {} });
    render(<App />);
    await userEvent.click(await screen.findByRole("button", { name: "Use" }));
    expect(await screen.findByText(/images in/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Start" }));
    await waitFor(() => expect(calls.some((c) => c.url === "/api/v1/jobs" && c.init.method === "POST")).toBe(true));
    const post = calls.find((c) => c.url === "/api/v1/jobs" && c.init.method === "POST");
    expect((post?.init.headers as Record<string, string>)["X-AnnotationFlow"]).toBe("1");
    const body = JSON.parse(String(post?.init.body)) as { source: { import_id: string }; stages: { name: string }[] };
    expect(body.source.import_id).toBe("imp_1");
    expect(body.stages.map((s) => s.name)).toEqual(["validate", "detect", "split", "export"]);
    expect(await screen.findByText("job_9")).toBeInTheDocument();
  });
});

describe("source tree", () => {
  it("contains no emoji", () => {
    const emoji = /[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}\u{1F000}-\u{1F2FF}]/u;
    const walk = (dir: string): string[] =>
      readdirSync(dir).flatMap((name) => {
        const path = join(dir, name);
        return statSync(path).isDirectory() ? walk(path) : [path];
      });
    const offenders = walk("src")
      .filter((f) => /\.(tsx?|css|svg|md)$/.test(f) && !f.endsWith("schema.d.ts"))
      .filter((f) => emoji.test(readFileSync(f, "utf8")));
    expect(offenders).toEqual([]);
  });
});
