/** FE-16 to FE-19: filtering, the card and picker, the download confirmation and the token that is never kept. */
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { buildJobRequest, detectorChosen } from "../../lib/jobRequest";
import { renderWithProviders, stubFetch } from "../../testing/utils";
import { DEFAULT_SETTINGS, WorkspaceProvider } from "../shell/workspace";
import { DownloadConfirmDialog } from "./DownloadConfirmDialog";
import { DownloadsMenu } from "./DownloadsMenu";
import { filterCatalog, ModelBrowserDialog, NO_FILTERS } from "./ModelBrowserDialog";
import { ObjectPickerDialog } from "./ObjectPickerDialog";
import { TOKEN_PROMISE } from "./TokenDialog";

const model = (id: string, extra: Record<string, unknown> = {}) => ({
  id,
  name: `Model ${id}`,
  family: "yolo",
  task: "detect",
  summary: "A detector.",
  publisher: { name: "P", logo: "ultralytics" },
  license: { spdx: "Apache-2.0", url: "https://example.test", note: "", group: "permissive" },
  runtime: "rt-onnx",
  platform: "github",
  size_bytes: 2_000_000,
  class_count: 2,
  tier: null,
  state: "not_downloaded",
  progress: null,
  requires_token: null,
  model_id: null,
  ...extra,
});

const card = (extra: Record<string, unknown> = {}) => ({
  ...model("a"),
  source_url: "https://example.test",
  classes: ["person", "stairs"],
  metrics: [],
  resources: {},
  files: [{ path: "a.onnx", size: 2_000_000, sha256: "0".repeat(64) }],
  runtime_status: "ready",
  license_accepted_at: null,
  download_id: null,
  download_status: null,
  ...extra,
});

const runtimes = { items: [{ name: "rt-onnx", title: "ONNX Runtime", status: "ready", formats: ["onnx"] }] };
const body = (init: RequestInit) => JSON.parse(String(init.body)) as Record<string, unknown>;

beforeEach(() => localStorage.clear());

describe("catalog filters", () => {
  it("combines family, licence, state and search", () => {
    const items = [
      model("a"),
      model("b", { family: "rod", state: "ready", license: { spdx: "AGPL-3.0-only", url: "u", note: "", group: "agpl" } }),
    ] as never[];
    const ids = (filters: Partial<typeof NO_FILTERS>) => filterCatalog(items, { ...NO_FILTERS, ...filters }).map((m) => m.id);
    expect(ids({})).toEqual(["a", "b"]);
    expect(ids({ family: "rod" })).toEqual(["b"]);
    expect(ids({ license: "permissive" })).toEqual(["a"]);
    expect(ids({ state: "ready" })).toEqual(["b"]);
    expect(ids({ q: "model a" })).toEqual(["a"]);
  });
});

describe("object picker", () => {
  it("returns the chosen classes and per-class thresholds", async () => {
    const apply = vi.fn();
    renderWithProviders(
      <ObjectPickerDialog title="Objects" names={["person", "stairs", "car"]} initial={{ classes: [], conf: 0.4, iou: 0.7, perClassConf: {} }} onCancel={() => {}} onApply={apply} />,
    );
    await userEvent.click(screen.getByRole("checkbox", { name: "car" }));
    await userEvent.type(screen.getByLabelText("Minimum confidence for stairs"), "0.8");
    await userEvent.click(screen.getByRole("button", { name: "Use these objects" }));
    expect(apply).toHaveBeenCalledWith({ classes: ["person", "stairs"], conf: 0.4, iou: 0.7, perClassConf: { stairs: 0.8 } });
    await userEvent.click(screen.getByRole("button", { name: "Select none" }));
    expect(screen.getByRole("button", { name: "Use these objects" })).toBeDisabled();
  });

  it("puts a catalog model into the detect stage", () => {
    const settings = {
      ...DEFAULT_SETTINGS,
      detector: { source: "catalog" as const, modelId: null, catalogId: "yolo26-n", iou: 0.6, classes: ["person"], perClassConf: { person: 0.5, car: 0.9 }, prompts: [], textConf: null, refine: null },
    };
    expect(buildJobRequest(settings).stages?.find((s) => s.name === "detect")?.config).toEqual({
      model_ref: "catalog:yolo26-n",
      conf: 0.4,
      iou: 0.6,
      classes: ["person"],
      per_class_conf: { person: 0.5 },
    });
    expect(detectorChosen({ ...settings, detector: { ...settings.detector, catalogId: null } })).toBe(false);
  });
});

describe("browser and download", () => {
  it("opens a card and downloads only after the licence is accepted", async () => {
    const calls = stubFetch({
      "/api/v1/models/catalog": { items: [model("a")], page: 1, page_size: 200, total: 1, total_pages: 1 },
      "/api/v1/models/catalog/a": card(),
      "/api/v1/downloads": (_url: URL, init: RequestInit) => (init.method === "POST" ? { download_id: "dl_1", status: "queued" } : { items: [] }),
      "/api/v1/runtimes": runtimes,
    });
    renderWithProviders(<ModelBrowserDialog onClose={() => {}} />);
    await userEvent.click(await screen.findByRole("button", { name: /Model a/ }));
    await userEvent.click(await screen.findByRole("button", { name: "Download" }));
    const dialog = screen.getByRole("dialog", { name: "Download model" });
    expect(dialog).toHaveTextContent("from GitHub");
    const go = within(dialog).getByRole("button", { name: "Download" });
    expect(go).toBeDisabled();
    await userEvent.click(within(dialog).getByRole("checkbox", { name: /I accept the Apache-2.0 licence/ }));
    await userEvent.click(go);
    await waitFor(() => expect(calls.some((c) => c.url === "/api/v1/downloads" && c.init.method === "POST")).toBe(true));
    const sent = calls.find((c) => c.init.method === "POST")!;
    expect(body(sent.init)).toEqual({ catalog_id: "a", accept_license: true });
  });

  it("sends a token once and keeps it out of storage and the query cache", async () => {
    const secret = "hf_" + "verysecretvalue".repeat(2);
    const calls = stubFetch({ "/api/v1/downloads": { download_id: "dl_1", status: "queued" } });
    const client = new QueryClient();
    const close = vi.fn();
    render(
      <QueryClientProvider client={client}>
        <WorkspaceProvider>
          <DownloadConfirmDialog card={card({ requires_token: "huggingface" }) as never} onClose={close} />
        </WorkspaceProvider>
      </QueryClientProvider>,
    );
    await userEvent.click(screen.getByRole("checkbox"));
    await userEvent.click(screen.getByRole("button", { name: "Download" }));
    expect(screen.getByText(TOKEN_PROMISE)).toBeInTheDocument();
    const field = screen.getByLabelText("Access token");
    expect(field).toHaveAttribute("type", "password");
    await userEvent.type(field, secret);
    await userEvent.click(screen.getByRole("button", { name: "Use once and download" }));
    await waitFor(() => expect(close).toHaveBeenCalled());
    expect(body(calls[0]!.init).token).toBe(secret);
    const cached = JSON.stringify([client.getQueryCache().getAll().map((q) => q.state), client.getMutationCache().getAll().map((m) => m.state)]);
    expect(cached).not.toContain(secret);
    for (let i = 0; i < localStorage.length; i += 1) expect(localStorage.getItem(localStorage.key(i)!)).not.toContain(secret);
    expect(document.body.innerHTML).not.toContain(secret);
  });

  it("shows a paused download in the top bar and resumes it", async () => {
    const paused = { id: "dl_1", catalog_id: "a", name: "Model a", status: "paused", bytes_done: 500, bytes_total: 1000, files_done: 0, files_total: 1, error_code: "network_error", needs_token: false, created_at: "", updated_at: "" };
    const calls = stubFetch({ "/api/v1/downloads": { items: [paused] }, "/api/v1/downloads/dl_1/resume": { download_id: "dl_1", status: "queued" } });
    renderWithProviders(<DownloadsMenu />);
    await userEvent.click(await screen.findByRole("button", { name: "Downloads" }));
    expect(screen.getByText(/The connection failed/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Resume" }));
    await waitFor(() => expect(calls.some((c) => c.url === "/api/v1/downloads/dl_1/resume")).toBe(true));
  });
});
