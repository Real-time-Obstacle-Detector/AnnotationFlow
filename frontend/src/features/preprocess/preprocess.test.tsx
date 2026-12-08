import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { DEFAULT_SETTINGS } from "../shell/workspace";
import { buildJobRequest, preprocessStages } from "../../lib/jobRequest";
import { renderWithProviders, stubFetch } from "../../testing/utils";
import { toSteps } from "../run/RunPanel";
import { initialJobLive } from "../job/jobState";
import { BeforeAfterSlider } from "./BeforeAfterSlider";
import { ParamsForm, schemaDefaults } from "./ParamsForm";
import { PreprocessSection } from "./PreprocessSection";

const claheSchema = {
  properties: {
    clip_limit: { type: "number", minimum: 1, maximum: 8, default: 2, title: "Clip Limit" },
    tile_grid: { type: "integer", minimum: 2, maximum: 32, default: 8, title: "Tile Grid" },
    progressive: { type: "boolean", default: true, title: "Progressive" },
    mode: { enum: ["max_side", "scale"], default: "max_side", title: "Mode" },
    width: { anyOf: [{ type: "integer", minimum: 1, maximum: 100 }, { type: "null" }], default: null, title: "Width" },
  },
};

describe("ParamsForm", () => {
  it("renders a control per property type and reports changes", async () => {
    const onChange = vi.fn();
    render(<ParamsForm schema={claheSchema} values={schemaDefaults(claheSchema)} onChange={onChange} />);
    expect(screen.getByText("Clip Limit")).toBeInTheDocument();
    expect(screen.getAllByRole("slider")).toHaveLength(3);
    expect(screen.getByRole("switch", { name: "Progressive" })).toBeChecked();
    expect(screen.getByRole("combobox", { name: "Mode" })).toBeInTheDocument();
    await userEvent.click(screen.getByRole("switch", { name: "Progressive" }));
    expect(onChange).toHaveBeenCalledWith(expect.objectContaining({ progressive: false, tile_grid: 8 }));
  });

  it("fills defaults and skips nulls", () => {
    expect(schemaDefaults(claheSchema)).toEqual({ clip_limit: 2, tile_grid: 8, progressive: true, mode: "max_side" });
  });
});

describe("BeforeAfterSlider", () => {
  it("moves the divider with the arrow keys and clamps at the ends", () => {
    render(<BeforeAfterSlider beforeUrl="/b.webp" afterUrl="/a.webp" stats={<span>12 KB</span>} />);
    const handle = screen.getByRole("slider", { name: "Before and after divider" });
    expect(handle).toHaveAttribute("aria-valuenow", "50");
    fireEvent.keyDown(handle, { key: "ArrowRight" });
    expect(handle).toHaveAttribute("aria-valuenow", "52");
    fireEvent.keyDown(handle, { key: "ArrowLeft", shiftKey: true });
    expect(handle).toHaveAttribute("aria-valuenow", "42");
    fireEvent.keyDown(handle, { key: "Home" });
    expect(handle).toHaveAttribute("aria-valuenow", "0");
    fireEvent.keyDown(handle, { key: "ArrowLeft" });
    expect(handle).toHaveAttribute("aria-valuenow", "0");
    expect(screen.getByText("12 KB")).toBeInTheDocument();
  });

  it("offers the overlay only when given", async () => {
    const { rerender } = render(<BeforeAfterSlider beforeUrl="/b" afterUrl="/a" />);
    expect(screen.queryByLabelText("Show detected boxes")).toBeNull();
    rerender(<BeforeAfterSlider beforeUrl="/b" afterUrl="/a" overlayUrl="/o" />);
    await userEvent.click(screen.getByLabelText("Show detected boxes"));
    expect(screen.getByAltText("After")).toHaveAttribute("src", "/o");
  });
});

describe("job request", () => {
  it("adds only the enabled stages, in run order, between validate and detect", () => {
    expect((buildJobRequest(DEFAULT_SETTINGS).stages ?? []).map((s) => s.name)).toEqual(["validate", "detect", "split", "export"]);
    const settings = {
      ...DEFAULT_SETTINGS,
      preprocess: {
        privacy: { ...DEFAULT_SETTINGS.preprocess.privacy, enabled: true },
        enhance: { enabled: true, onlyIfDark: true, ops: [{ op: "clahe", params: { clip_limit: 3 } }] },
        compress: { ...DEFAULT_SETTINGS.preprocess.compress, enabled: true, format: "webp" as const, formatParams: { quality: 70 }, geometry: "resize" as const, geometryParams: { max_side: 640 } },
        augment: { enabled: true, seed: 7, ops: [{ op: "flip", params: {} }] },
      },
    };
    const stages = buildJobRequest(settings).stages ?? [];
    expect(stages.map((s) => s.name)).toEqual(["validate", "privacy", "enhance", "compress", "augment", "detect", "split", "export"]);
    const byName = Object.fromEntries(stages.map((s) => [s.name, s.config]));
    expect(byName.enhance).toEqual({ ops: [{ op: "clahe", params: { clip_limit: 3 } }], auto: { only_if_dark: true } });
    expect(byName.compress).toEqual({ format: "webp", webp: { quality: 70 }, resize: { max_side: 640 } });
    expect(byName.augment).toEqual({ seed: 7, ops: [{ op: "flip", params: {} }] });
    expect(preprocessStages({ ...settings, preprocess: { ...settings.preprocess, enhance: { ...settings.preprocess.enhance, ops: [] } } }).map((s) => s.name)).not.toContain("enhance");
  });

  it("shows enabled pre-processing stages in the stepper", () => {
    expect(toSteps(initialJobLive(), ["compress", "privacy"]).map((s) => s.id)).toEqual([
      "import", "validate", "privacy", "compress", "detect", "split", "export",
    ]);
  });
});

describe("PreprocessSection", () => {
  const target = (id: string, state: string) => ({
    id, model: `m-${id}`, title: id === "face" ? "YuNet face detector" : "LPD-YuNet plate detector", state, error: null,
    license: "MIT", source_url: "https://example.test", download_url: `https://example.test/${id}.onnx`, sha256: null, defaults: {},
  });

  it("asks for confirmation before downloading missing models", async () => {
    const calls = stubFetch({
      "/api/v1/preprocess/privacy/targets": { items: [target("face", "not_downloaded"), target("plate", "ready")], note: "Blurring does not guarantee anonymity." },
      "/api/v1/preprocess/privacy/models/download": { targets: ["face"], state: "downloading" },
    });
    renderWithProviders(<PreprocessSection />, { preprocess: { ...DEFAULT_SETTINGS.preprocess, privacy: { ...DEFAULT_SETTINGS.preprocess.privacy, enabled: true } } });
    await userEvent.click(screen.getByRole("button", { name: /Privacy/ }));
    await userEvent.click(await screen.findByRole("button", { name: "Get models" }));
    expect(calls.some((c) => c.url.endsWith("/models/download"))).toBe(false);
    await userEvent.click(await screen.findByRole("button", { name: "Download" }));
    await waitFor(() => expect(calls.some((c) => c.url.endsWith("/models/download"))).toBe(true));
    const post = calls.find((c) => c.url.endsWith("/models/download"));
    expect(JSON.parse(String(post?.init.body))).toEqual({ confirm: true, targets: ["face"] });
  });

  it("loads the augment catalogue and shows the predicted image count", async () => {
    stubFetch({
      "/api/v1/preprocess/augment/ops": { items: [{ id: "flip", title: "Flip", group: "geometry", variants: null, hint: null, variant_hints: {}, geometric: true, params_schema: { properties: {} }, doc: "" }] },
      "/api/v1/preprocess/augment/plan": { images_in: 5, images_out: 10, per_op: { flip: 5 }, warnings: [] },
    });
    renderWithProviders(<PreprocessSection />, {
      importId: "imp_1",
      preprocess: { ...DEFAULT_SETTINGS.preprocess, augment: { enabled: true, seed: 1, ops: [{ op: "flip", params: {} }] } },
    });
    await userEvent.click(screen.getByRole("button", { name: /Augment/ }));
    expect(await screen.findByTestId("augment-plan")).toHaveTextContent("5 images in, 10 images out");
    expect(screen.getByRole("button", { name: "Remove Flip" })).toBeInTheDocument();
  });
});
