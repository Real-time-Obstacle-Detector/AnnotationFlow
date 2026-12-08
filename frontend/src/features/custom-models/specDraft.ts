/** The editable form of a `model.yaml` spec: defaults, the payload sent to the API and class-file parsing. */

export interface InputDraft {
  size: [number, number];
  resize: "letterbox" | "stretch" | "none";
  pad_value: number;
  color: "rgb" | "bgr";
  scale: number;
  mean: number[];
  std: number[];
  layout: "nchw" | "nhwc";
  dtype: "float32" | "float16" | "uint8" | "int8";
}

export interface OutputDraft {
  layout: string;
  normalized_boxes: boolean;
  end_to_end: boolean;
}

export interface SpecDraft {
  name: string;
  format: string;
  classes: string[];
  input: InputDraft | null;
  output: OutputDraft | null;
  defaults: { conf: number; iou: number; max_det: number };
  variant: string | null;
  notes: string;
}

export const TENSOR_FORMATS = ["torchscript", "onnx", "tf_savedmodel", "keras", "tflite"];
export const LAYOUTS: { value: string; label: string; shape: string }[] = [
  { value: "yolo_v8", label: "YOLOv8 / 11 / 12", shape: "(1, 4 + classes, N)" },
  { value: "yolo_e2e", label: "YOLO end to end", shape: "(1, K, 6) = x1, y1, x2, y2, score, class" },
  { value: "yolo_v5", label: "YOLOv5", shape: "(1, N, 5 + classes)" },
  { value: "yolox", label: "YOLOX", shape: "(1, N, 5 + classes), grid not applied" },
  { value: "detr", label: "DETR family", shape: "logits (1, Q, classes) and boxes (1, Q, 4)" },
  { value: "ssd", label: "SSD", shape: "boxes (1, N, 4), classes, scores, count" },
];
export const RFDETR_VARIANTS = ["nano", "small", "medium", "base", "large"];

export function toDraft(raw: Record<string, unknown>): SpecDraft {
  const spec = raw as Partial<SpecDraft> & { classes?: string[] | "open" };
  return {
    name: spec.name ?? "",
    format: spec.format ?? "onnx",
    classes: Array.isArray(spec.classes) ? [...spec.classes] : [],
    input: spec.input ?? null,
    output: spec.output ?? null,
    defaults: spec.defaults ?? { conf: 0.25, iou: 0.7, max_det: 300 },
    variant: spec.variant ?? null,
    notes: spec.notes ?? "",
  };
}

export function toPayload(draft: SpecDraft): Record<string, unknown> {
  const tensor = TENSOR_FORMATS.includes(draft.format);
  return {
    spec_version: 1,
    name: draft.name.trim(),
    format: draft.format,
    // The API fills in the real file names.
    files: { model: "model" },
    classes: draft.classes.map((c) => c.trim()).filter(Boolean),
    ...(tensor && draft.input ? { input: draft.input } : {}),
    ...(draft.output ? { output: draft.output } : {}),
    ...(draft.format === "rfdetr" ? { variant: draft.variant ?? "base" } : {}),
    defaults: draft.defaults,
    notes: draft.notes,
  };
}

const unquote = (value: string) => value.trim().replace(/^["']|["']$/g, "");

/** Class names from `labels.txt` (one per line) or the `names` block of a YOLO `data.yaml`. */
export function parseClassFile(fileName: string, text: string): string[] {
  const lines = text.split(/\r?\n/);
  if (!/\.ya?ml$/i.test(fileName)) return lines.map((l) => l.trim()).filter(Boolean);
  const start = lines.findIndex((l) => /^names\s*:/.test(l));
  if (start < 0) return [];
  const inline = lines[start]!.replace(/^names\s*:/, "").trim();
  if (inline.startsWith("[")) return inline.replace(/^\[|\]$/g, "").split(",").map(unquote).filter(Boolean);
  const entries: { id: number; name: string }[] = [];
  for (const line of lines.slice(start + 1)) {
    if (line.trim() === "" || line.trim().startsWith("#")) continue;
    const listed = /^\s*-\s+(.*)$/.exec(line);
    const keyed = /^\s+(\d+)\s*:\s*(.*)$/.exec(line);
    if (listed) entries.push({ id: entries.length, name: unquote(listed[1]!) });
    else if (keyed) entries.push({ id: Number(keyed[1]), name: unquote(keyed[2]!) });
    else break;
  }
  return entries.sort((a, b) => a.id - b.id).map((e) => e.name);
}
