/** FE-21, FE-22 and the Phase 5 pickers: presets, themes, text prompts, SAM refinement and ONNX export. */
import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import type { JobSettings } from "../../api/types";
import { buildJobRequest } from "../../lib/jobRequest";
import { settingsFromDefinition } from "../../lib/presetSettings";
import { chooseTheme, currentTheme } from "../../lib/theme";
import { renderWithProviders, stubFetch } from "../../testing/utils";
import { ExportOnnxButton } from "../catalog/ExportOnnxButton";
import { PromptPickerDialog } from "../catalog/PromptPickerDialog";
import { ThemeToggle } from "../shell/ThemeToggle";
import { DEFAULT_SETTINGS } from "../shell/workspace";
import { PresetsSection } from "./PresetsSection";

const custom: JobSettings = {
  ...DEFAULT_SETTINGS,
  confidence: 0.3,
  split: { train: 0.8, val: 0.1, test: 0.1, seed: 7 },
  formats: ["yolo", "coco"],
  visualize: true,
  zip: false,
  detector: { ...DEFAULT_SETTINGS.detector, source: "catalog", catalogId: "grounding-dino-tiny", iou: 0.5, prompts: ["stairs", "pole"], textConf: 0.3, refine: "sam2.1-tiny", perClassConf: { pole: 0.6 } },
  preprocess: {
    privacy: { enabled: true, targets: ["face"], faceScore: 0.7, plateScore: 0.8, strength: 2 },
    enhance: { enabled: true, ops: [{ op: "clahe", params: { clip_limit: 3 } }], onlyIfDark: true },
    compress: { enabled: true, geometry: "resize", geometryParams: { max_side: 640 }, format: "webp", formatParams: { quality: 80 }, quantize: false, quantizeParams: {} },
    augment: { enabled: true, seed: 3, ops: [{ op: "flip", params: {} }] },
  },
};

beforeEach(() => {
  localStorage.clear();
  delete document.documentElement.dataset.theme;
});

describe("preset round trip", () => {
  it("restores every setting a job definition holds", () => {
    const restored = { ...DEFAULT_SETTINGS, ...settingsFromDefinition(buildJobRequest(custom), DEFAULT_SETTINGS) };
    expect(buildJobRequest(restored).stages).toEqual(buildJobRequest(custom).stages);
    expect(restored.detector).toMatchObject({ catalogId: "grounding-dino-tiny", prompts: ["stairs", "pole"], refine: "sam2.1-tiny" });
    expect(restored.preprocess.compress).toMatchObject({ geometry: "resize", format: "webp" });
  });

  it("keeps the typed Roboflow key and turns absent stages off", () => {
    const current = { ...custom, roboflow: { apiKey: "typed", workspace: "w", workflowId: "f" } };
    const restored = settingsFromDefinition({ stages: [{ name: "detect", config: { model_ref: "roboflow:default" } }] }, current);
    expect(restored.roboflow?.apiKey).toBe("typed");
    expect(restored.preprocess?.privacy.enabled).toBe(false);
    expect(restored.detector?.source).toBe("roboflow");
  });
});

describe("PresetsSection", () => {
  it("saves without the import or the key", async () => {
    const calls = stubFetch({
      "/api/v1/presets": (_url: URL, init: RequestInit) => (init.method === "POST" ? { id: "pre_1" } : { items: [] }),
    });
    renderWithProviders(<PresetsSection />, { ...custom, importId: "imp_9", detector: DEFAULT_SETTINGS.detector, roboflow: { apiKey: "sekret", workspace: "ws", workflowId: "wf" } });
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    await userEvent.type(screen.getByLabelText("Preset name"), "Street");
    await userEvent.click(screen.getByRole("button", { name: "Save preset" }));
    await waitFor(() => expect(calls.some((c) => c.init.method === "POST")).toBe(true));
    const sent = String(calls.find((c) => c.init.method === "POST")!.init.body);
    expect(sent).toContain('"name":"Street"');
    expect(sent).not.toContain("sekret");
    expect(sent).not.toContain("imp_9");
  });
});

describe("theme", () => {
  it("switches and remembers the choice", async () => {
    renderWithProviders(<ThemeToggle />);
    await userEvent.click(screen.getByRole("button", { name: "Use dark theme" }));
    expect(document.documentElement.dataset.theme).toBe("dark");
    expect(currentTheme()).toBe("dark");
    await userEvent.click(screen.getByRole("button", { name: "Use light theme" }));
    expect(document.documentElement.dataset.theme).toBe("light");
    chooseTheme("dark");
    expect(currentTheme()).toBe("dark");
  });
});

describe("prompt picker", () => {
  const initial = { prompts: [], conf: 0.25, iou: 0.7, textConf: null, perClassConf: {} };

  it("adds chips by Enter and from suggestions, with a text threshold for Grounding DINO", async () => {
    const apply = vi.fn();
    renderWithProviders(<PromptPickerDialog title="Objects" kind="grounding" suggestions={{ rod: ["Stairs", "Bench"] }} initial={initial} onCancel={() => {}} onApply={apply} />);
    await userEvent.type(screen.getByLabelText("Object to find"), "fire hydrant, pole{Enter}");
    await userEvent.click(screen.getByRole("button", { name: "Stairs" }));
    await userEvent.click(screen.getByRole("button", { name: "Remove pole" }));
    await userEvent.type(screen.getByLabelText("Minimum confidence for Stairs"), "0.5");
    await userEvent.click(screen.getByRole("button", { name: "Find these objects" }));
    expect(apply).toHaveBeenCalledWith({ prompts: ["fire hydrant", "Stairs"], conf: 0.25, iou: 0.7, textConf: 0.25, perClassConf: { Stairs: 0.5 } });
  });

  it("hides scores for a model that has none", () => {
    renderWithProviders(<PromptPickerDialog title="Objects" kind="noScores" suggestions={{}} initial={{ ...initial, prompts: ["a"] }} onCancel={() => {}} onApply={() => {}} />);
    expect(screen.getByText(/gives no confidence scores/)).toBeInTheDocument();
    expect(screen.queryByText("Text confidence")).not.toBeInTheDocument();
    expect(within(screen.getByRole("list", { name: "Objects to find" })).queryByRole("spinbutton")).not.toBeInTheDocument();
  });
});

describe("ONNX export", () => {
  it("starts the export and reports the new model", async () => {
    stubFetch({
      "/api/v1/models/mdl_1/export-onnx": { export_id: "exp_1" },
      "/api/v1/models/exports/exp_1": { export_id: "exp_1", status: "completed", model_id: "mdl_2" },
    });
    renderWithProviders(<ExportOnnxButton modelId="mdl_1" />);
    await userEvent.click(screen.getByRole("button", { name: "Export to ONNX" }));
    expect(await screen.findByText("Added to My models")).toBeInTheDocument();
  });
});
