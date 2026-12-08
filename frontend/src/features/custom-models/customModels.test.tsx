/** FE-13 to FE-15: the model list, the add wizard with its trust steps, the detector picker and runtime install. */
import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { buildJobRequest, detectorChosen } from "../../lib/jobRequest";
import { FakeEventSource, renderWithProviders, stubFetch } from "../../testing/utils";
import { Sidebar } from "../shell/Sidebar";
import { DEFAULT_SETTINGS } from "../shell/workspace";
import { MyModelsPanel } from "./MyModelsPanel";
import { parseClassFile, toDraft, toPayload } from "./specDraft";
import { TrustDialog } from "./TrustDialog";

const runtime = (status: string) => ({
  items: [{ name: "rt-onnx", title: "ONNX Runtime", status, formats: ["onnx"], install_size_estimate_mb: 300 }],
});

const model = {
  id: "mdl_1",
  origin: "custom",
  name: "Sidewalk",
  format: "onnx",
  runtime: "rt-onnx",
  runtime_status: "ready",
  classes: ["person", "stairs"],
  storage: "copy",
  state: "ready",
  state_reason: null,
  path: "/m.onnx",
  size_bytes: 10,
  has_adapter: false,
  notes: "",
  added_at: "2026-12-07T00:00:00Z",
  last_used_at: null,
};

const input = { size: [640, 640], resize: "letterbox", pad_value: 114, color: "rgb", scale: 0.0039, mean: [0, 0, 0], std: [1, 1, 1], layout: "nchw", dtype: "float32" };

const inspected = (extra: Record<string, unknown> = {}) => ({
  format: "onnx",
  runtime: "rt-onnx",
  runtime_status: "ready",
  facts: { inputs: [{ name: "images", shape: [1, 3, 640, 640], dtype: "float32" }], outputs: [], metadata: {}, classes: ["person"] },
  suggested_spec: { name: "best", format: "onnx", classes: ["person"], input, output: { layout: "yolo_v8", normalized_boxes: false, end_to_end: false } },
  confidence: { format: "certain", layout: "likely" },
  layout_reason: "shapes look like YOLOv8",
  warnings: [],
  adapter: null,
  can_probe: false,
  needs_code_trust: false,
  ...extra,
});

const body = (init: RequestInit) => JSON.parse(String(init.body)) as Record<string, any>;

beforeEach(() => localStorage.clear());

describe("spec draft", () => {
  it("reads class names from labels.txt and the data.yaml styles", () => {
    expect(parseClassFile("labels.txt", "person\n\n stairs \n")).toEqual(["person", "stairs"]);
    expect(parseClassFile("data.yaml", "nc: 2\nnames: ['person', \"stairs\"]\n")).toEqual(["person", "stairs"]);
    expect(parseClassFile("data.yaml", "names:\n  1: stairs\n  0: person\nnc: 2\n")).toEqual(["person", "stairs"]);
    expect(parseClassFile("data.yaml", "names:\n- person\n- stairs\n")).toEqual(["person", "stairs"]);
  });

  it("sends tensor blocks only for tensor formats and the variant only for RF-DETR", () => {
    const framework = toPayload({ ...toDraft({ name: " a ", format: "ultralytics_pt", classes: ["x", " "], input }) });
    expect(framework).toMatchObject({ name: "a", classes: ["x"] });
    expect(framework).not.toHaveProperty("input");
    expect(framework).not.toHaveProperty("variant");
    expect(toPayload(toDraft({ format: "rfdetr", classes: ["x"] }))).toMatchObject({ variant: "base" });
  });
});

describe("detector choice", () => {
  it("builds a custom detect stage without the Roboflow key", () => {
    const settings = {
      ...DEFAULT_SETTINGS,
      importId: "imp_1",
      roboflow: { apiKey: "secret", workspace: "ws", workflowId: "wf" },
      detector: { source: "custom" as const, modelId: "mdl_1", catalogId: null, iou: 0.5, classes: ["person"], perClassConf: {}, prompts: [], textConf: null, refine: null },
    };
    const request = buildJobRequest(settings);
    expect(request.stages?.find((s) => s.name === "detect")?.config).toEqual({ model_ref: "custom:mdl_1", conf: 0.4, iou: 0.5, classes: ["person"] });
    expect(request.roboflow).toBeUndefined();
    expect(detectorChosen({ ...settings, detector: { ...settings.detector, modelId: null } })).toBe(false);
  });

  it("switches the sidebar to your own model and says images stay local", async () => {
    stubFetch({
      "/api/v1/sources/roboflow/config": { api_url: "x", api_key_set: false, workspace_name: "ws", workflow_id: "wf", use_cache: true, confidence: 0.4 },
      "/api/v1/models/installed": { items: [model] },
      "/api/v1/runtimes": runtime("ready"),
    });
    renderWithProviders(<Sidebar />);
    expect(screen.getByText("Your images are uploaded to Roboflow for annotation.")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("radio", { name: /Your own model/ }));
    expect(screen.getByText("Your images stay on this computer.")).toBeInTheDocument();
    expect(screen.queryByLabelText("Workflow id")).not.toBeInTheDocument();
    expect(await screen.findByRole("combobox", { name: "Model" })).toBeInTheDocument();
  });
});

describe("MyModelsPanel", () => {
  it("lists models and offers a review when the file changed", async () => {
    const calls = stubFetch({
      "/api/v1/models/installed": { items: [{ ...model, state: "broken", state_reason: "m.onnx changed on disk." }] },
      "/api/v1/runtimes": runtime("ready"),
      "/api/v1/models/mdl_1/verify": model,
    });
    renderWithProviders(<MyModelsPanel />);
    const row = await screen.findByRole("listitem", { name: "Sidewalk" });
    expect(within(row).getByText("Changed on disk")).toBeInTheDocument();
    await userEvent.click(within(row).getByRole("button", { name: "Review" }));
    await userEvent.click(screen.getByRole("button", { name: "Use the new files" }));
    await waitFor(() => expect(calls.some((c) => c.url === "/api/v1/models/mdl_1/verify")).toBe(true));
    expect(body(calls.find((c) => c.url.endsWith("/verify"))!.init)).toMatchObject({ accept_changes: true });
  });

  it("installs a runtime only after the confirmation and shows its progress", async () => {
    FakeEventSource.instances = [];
    vi.stubGlobal("EventSource", FakeEventSource);
    const calls = stubFetch({
      "/api/v1/models/installed": { items: [] },
      "/api/v1/runtimes": runtime("missing"),
      "/api/v1/runtimes/rt-onnx/install": { job_id: "rt_1", events_url: "/api/v1/runtimes/installs/rt_1/events" },
    });
    renderWithProviders(<MyModelsPanel />);
    const row = await screen.findByRole("listitem", { name: "rt-onnx" });
    await userEvent.click(within(row).getByRole("button", { name: "Install" }));
    expect(screen.getByText(/about 300 MB/)).toBeInTheDocument();
    expect(calls.some((c) => c.url.endsWith("/install"))).toBe(false);
    await userEvent.click(screen.getByRole("button", { name: "Install rt-onnx" }));
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    const stream = FakeEventSource.instances[0]!;
    expect(stream.url).toBe("/api/v1/runtimes/installs/rt_1/events");
    act(() => {
      stream.emit("log", { message: "Downloading onnxruntime" }, 1);
      stream.emit("job_status", { status: "completed" }, 2);
    });
    expect(await screen.findByText("rt-onnx is ready.")).toBeInTheDocument();
    expect(screen.getByLabelText("Install log")).toHaveTextContent("Downloading onnxruntime");
  });
});

describe("Add model wizard", () => {
  const routes = (result: unknown) => ({
    "/api/v1/models/installed": { items: [model] },
    "/api/v1/runtimes": runtime("ready"),
    "/api/v1/models/custom/inspect": result,
    "/api/v1/models/custom": { model_id: "mdl_1", state: "ready" },
  });

  async function toDetails(tile: RegExp, adapter = false) {
    renderWithProviders(<MyModelsPanel />);
    await userEvent.click(screen.getByRole("button", { name: "Add model" }));
    await userEvent.click(screen.getByRole("button", { name: tile }));
    await userEvent.type(screen.getByLabelText(adapter ? "Weights file" : "Model file or folder"), "/m/best.onnx");
    if (adapter) await userEvent.type(screen.getByLabelText("adapter.py"), "/m/adapter.py");
    await userEvent.click(screen.getByRole("button", { name: "Inspect" }));
    await screen.findByText("Detected");
  }

  it("goes from framework to test with the spec the user confirmed", async () => {
    const calls = stubFetch(routes(inspected()));
    await toDetails(/^ONNX/);
    expect(screen.getByText(/Check the output layout/)).toBeInTheDocument();
    const name = screen.getByLabelText("Name");
    await userEvent.clear(name);
    await userEvent.type(name, "Mine");
    await userEvent.click(screen.getByRole("button", { name: "Add class" }));
    await userEvent.type(screen.getByLabelText("Class 1"), "stairs");
    await userEvent.click(screen.getByRole("button", { name: "Add model" }));
    expect(await screen.findByText("Saved under My models.")).toBeInTheDocument();
    const sent = body(calls.find((c) => c.url === "/api/v1/models/custom")!.init);
    expect(sent).toMatchObject({ path: "/m/best.onnx", link_mode: "copy", trust_code: false });
    expect(sent.spec).toMatchObject({ name: "Mine", classes: ["person", "stairs"], output: { layout: "yolo_v8" } });
    expect(screen.getByRole("button", { name: "Run test" })).toBeInTheDocument();
  });

  it("will not add a pickled checkpoint until the user trusts it", async () => {
    stubFetch(routes(inspected({ format: "ultralytics_pt", needs_code_trust: true, suggested_spec: { name: "y", format: "ultralytics_pt", classes: ["person"] } })));
    await toDetails(/^Ultralytics/);
    const add = screen.getByRole("button", { name: "Add model" });
    expect(add).toBeDisabled();
    await userEvent.click(screen.getByRole("checkbox", { name: /I trust where it came from/ }));
    expect(add).toBeEnabled();
  });

  it("shows the adapter in a trust dialog before registering it", async () => {
    const adapter = { path: "/m/adapter.py", sha256: "ab".repeat(32), size_bytes: 20, first_lines: ["def build(): ..."], total_lines: 1 };
    const calls = stubFetch(routes(inspected({ format: "torch_adapter", adapter, suggested_spec: { name: "a", format: "torch_adapter", classes: ["person"] } })));
    await toDetails(/custom code/, true);
    await userEvent.click(screen.getByRole("button", { name: "Add model" }));
    expect(screen.getByLabelText("Adapter code")).toHaveTextContent("def build");
    expect(calls.some((c) => c.url === "/api/v1/models/custom")).toBe(false);
    const use = screen.getByRole("button", { name: "Use this adapter" });
    expect(use).toBeDisabled();
    await userEvent.click(screen.getByRole("checkbox", { name: /I trust this code/ }));
    await userEvent.click(use);
    await waitFor(() => expect(calls.some((c) => c.url === "/api/v1/models/custom")).toBe(true));
    expect(body(calls.find((c) => c.url === "/api/v1/models/custom")!.init).adapter_trust).toEqual({ sha256: adapter.sha256, confirmed: true });
  });
});

describe("TrustDialog", () => {
  it("starts unticked", () => {
    renderWithProviders(<TrustDialog open adapter={null} onCancel={() => {}} onTrust={() => {}} />);
    expect(screen.getByRole("checkbox")).not.toBeChecked();
    expect(screen.getByRole("button", { name: "Use this adapter" })).toBeDisabled();
  });
});
