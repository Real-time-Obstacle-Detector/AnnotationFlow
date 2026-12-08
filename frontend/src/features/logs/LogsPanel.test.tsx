import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";

import { renderWithProviders, stubFetch } from "../../testing/utils";
import { LogsPanel } from "./LogsPanel";

const record = (seq: number, over: Record<string, unknown> = {}) => ({
  ts: "2026-01-01T10:00:00Z",
  seq,
  job_id: "job_1",
  level: "info",
  tag: "#detect",
  stage: "detect",
  image: `img_${seq}.jpg`,
  item_id: null,
  message: `found 2 boxes in img_${seq}.jpg`,
  data: null,
  ...over,
});

function Harness() {
  const [query, setQuery] = useState("");
  return <LogsPanel jobId="job_1" query={query} onQueryChange={setQuery} live={false} />;
}

describe("LogsPanel", () => {
  it("shows image names in lines, tag chips with counts, and sends tags to the API", async () => {
    const calls = stubFetch({
      "/api/v1/jobs/job_1/logs": { items: [record(1), record(2, { level: "warning", message: "skipped, no detections" })], page: 1, page_size: 500, total: 2, total_pages: 1 },
      "/api/v1/jobs/job_1/logs/tags": { tags: [{ tag: "#detect", count: 12, warnings: 1, errors: 0 }, { tag: "#import", count: 5 }] },
      "/api/v1/jobs/job_1/logs/files": { files: [{ name: "detect.txt", bytes: 10, url: "/api/v1/jobs/job_1/logs/files/detect.txt" }] },
    });
    renderWithProviders(<Harness />);

    const list = await screen.findByRole("log", { name: "Log lines" });
    await waitFor(() => expect(within(list).getByText("img_1.jpg")).toBeInTheDocument());
    const chip = await screen.findByRole("button", { name: /#detect/ });
    expect(chip).toHaveTextContent("12");
    expect(chip).toHaveAttribute("aria-pressed", "false");

    await userEvent.click(chip);
    expect(screen.getByRole("searchbox", { name: "Search logs" })).toHaveValue("#detect");
    await waitFor(() =>
      expect(calls.some((c) => c.url.includes("/logs?") && c.url.includes("tag=%23detect"))).toBe(true),
    );
    expect(screen.getByRole("button", { name: /#detect/ })).toHaveAttribute("aria-pressed", "true");
    expect(await screen.findByRole("link", { name: /detect.txt/ })).toHaveAttribute("href", "/api/v1/jobs/job_1/logs/files/detect.txt");
  });

  it("parses level and text from the search box into query parameters", async () => {
    const calls = stubFetch({
      "/api/v1/jobs/job_1/logs": { items: [], page: 1, page_size: 500, total: 0, total_pages: 1 },
      "/api/v1/jobs/job_1/logs/tags": { tags: [] },
      "/api/v1/jobs/job_1/logs/files": { files: [] },
    });
    renderWithProviders(<Harness />);
    await userEvent.type(await screen.findByRole("searchbox", { name: "Search logs" }), "level:error boom");
    await waitFor(() => {
      const last = calls.filter((c) => c.url.includes("/logs?")).at(-1)?.url ?? "";
      expect(last).toContain("level=error");
      expect(last).toContain("q=boom");
    });
    expect(await screen.findByText("No lines match")).toBeInTheDocument();
  });

  it("renders only a window of a long page", async () => {
    const items = Array.from({ length: 500 }, (_, i) => record(i + 1));
    stubFetch({
      "/api/v1/jobs/job_1/logs": { items, page: 1, page_size: 500, total: 500, total_pages: 1 },
      "/api/v1/jobs/job_1/logs/tags": { tags: [] },
      "/api/v1/jobs/job_1/logs/files": { files: [] },
    });
    renderWithProviders(<Harness />);
    const list = await screen.findByRole("log", { name: "Log lines" });
    await waitFor(() => expect(within(list).getAllByRole("listitem").length).toBeGreaterThan(0));
    expect(within(list).getAllByRole("listitem").length).toBeLessThan(40);
  });
});
