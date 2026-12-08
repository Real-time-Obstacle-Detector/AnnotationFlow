/** The `model.yaml` form: name, classes, input preprocessing, output layout, defaults and yaml import. */
import { FileUp } from "lucide-react";
import { useRef } from "react";

import { ApiError } from "../../api/client";
import { useParseSpec } from "../../api/modelHooks";
import { Button, Field, Select, Slider, Switch } from "../../components/ui";
import { ClassesTable } from "./ClassesTable";
import { LAYOUTS, RFDETR_VARIANTS, TENSOR_FORMATS, toDraft } from "./specDraft";
import type { InputDraft, OutputDraft, SpecDraft } from "./specDraft";

const options = (values: string[]) => values.map((value) => ({ value, label: value }));

function yamlErrors(error: unknown): string[] {
  if (!(error instanceof ApiError)) return [];
  const details = error.details as { errors?: { line: number | null; message: string }[] } | undefined;
  return (details?.errors ?? []).map((e) => (e.line ? `Line ${e.line}: ${e.message}` : e.message));
}

function NumberInput({ label, value, onChange, step }: { label: string; value: number; onChange: (v: number) => void; step?: number }) {
  return (
    <Field label={label}>
      {(props) => (
        <input
          {...props}
          type="number"
          step={step ?? "any"}
          value={value}
          onChange={(e) => {
            const next = Number(e.target.value);
            if (e.target.value !== "" && Number.isFinite(next)) onChange(next);
          }}
        />
      )}
    </Field>
  );
}

export function SpecForm({ draft, onChange }: { draft: SpecDraft; onChange: (draft: SpecDraft) => void }) {
  const set = (patch: Partial<SpecDraft>) => onChange({ ...draft, ...patch });
  const parse = useParseSpec();
  const yaml = useRef<HTMLInputElement>(null);
  const tensor = TENSOR_FORMATS.includes(draft.format);
  const input = draft.input;
  const output: OutputDraft = draft.output ?? { layout: "yolo_v8", normalized_boxes: false, end_to_end: false };
  const setInput = (patch: Partial<InputDraft>) => input && set({ input: { ...input, ...patch } });
  const layout = LAYOUTS.find((l) => l.value === output.layout);

  return (
    <div className="stack">
      <div className="inline">
        <Button size="sm" icon={<FileUp size={14} aria-hidden />} loading={parse.isPending} onClick={() => yaml.current?.click()}>
          Import model.yaml
        </Button>
        <input
          ref={yaml}
          type="file"
          accept=".yaml,.yml"
          aria-label="model.yaml file"
          className="visually-hidden"
          onChange={(e) => {
            const selected = e.target.files?.[0];
            // The format and files stay those of the inspected model.
            if (selected) parse.mutate(selected, { onSuccess: ({ spec }) => onChange({ ...toDraft(spec), format: draft.format }) });
            e.target.value = "";
          }}
        />
      </div>
      {parse.error && (
        <div role="alert" className="field-error stack">
          <span>{parse.error.message}</span>
          {yamlErrors(parse.error).map((line) => (
            <span key={line}>{line}</span>
          ))}
        </div>
      )}
      <Field label="Name">{(props) => <input {...props} value={draft.name} onChange={(e) => set({ name: e.target.value })} />}</Field>
      <ClassesTable classes={draft.classes} onChange={(classes) => set({ classes })} />

      {draft.format === "rfdetr" && (
        <Field label="RF-DETR size">
          {(props) => (
            <Select {...props} value={draft.variant ?? "base"} onValueChange={(variant) => set({ variant })} options={options(RFDETR_VARIANTS)} />
          )}
        </Field>
      )}

      {tensor && input && (
        <>
          <fieldset className="spec-group">
            <legend className="field-label">Input</legend>
            <div className="row">
              <NumberInput label="Height" value={input.size[0]} step={1} onChange={(h) => setInput({ size: [h, input.size[1]] })} />
              <NumberInput label="Width" value={input.size[1]} step={1} onChange={(w) => setInput({ size: [input.size[0], w] })} />
            </div>
            <div className="row">
              <Field label="Resize">
                {(props) => (
                  <Select {...props} value={input.resize} onValueChange={(v) => setInput({ resize: v as InputDraft["resize"] })} options={options(["letterbox", "stretch", "none"])} />
                )}
              </Field>
              <Field label="Colour order">
                {(props) => (
                  <Select {...props} value={input.color} onValueChange={(v) => setInput({ color: v as InputDraft["color"] })} options={options(["rgb", "bgr"])} />
                )}
              </Field>
            </div>
            <div className="row">
              <Field label="Tensor layout">
                {(props) => (
                  <Select {...props} value={input.layout} onValueChange={(v) => setInput({ layout: v as InputDraft["layout"] })} options={options(["nchw", "nhwc"])} />
                )}
              </Field>
              <Field label="Data type">
                {(props) => (
                  <Select {...props} value={input.dtype} onValueChange={(v) => setInput({ dtype: v as InputDraft["dtype"] })} options={options(["float32", "float16", "uint8", "int8"])} />
                )}
              </Field>
            </div>
            <NumberInput label="Pixel scale (1/255 = 0.00392)" value={input.scale} onChange={(scale) => setInput({ scale })} />
          </fieldset>
          <fieldset className="spec-group">
            <legend className="field-label">Output</legend>
            <Field label="Layout" hint={layout ? `Expects ${layout.shape}` : undefined}>
              {(props) => (
                <Select
                  {...props}
                  value={output.layout}
                  onValueChange={(v) => set({ output: { ...output, layout: v, end_to_end: v === "yolo_e2e" } })}
                  options={LAYOUTS.map(({ value, label }) => ({ value, label }))}
                />
              )}
            </Field>
            <Switch label="Boxes are 0 to 1 (normalised)" checked={output.normalized_boxes} onCheckedChange={(v) => set({ output: { ...output, normalized_boxes: v } })} />
          </fieldset>
        </>
      )}

      <Slider label="Default confidence" value={draft.defaults.conf} onValueChange={(conf) => set({ defaults: { ...draft.defaults, conf } })} format={(v) => v.toFixed(2)} />
      <Slider label="Default NMS IoU" value={draft.defaults.iou} onValueChange={(iou) => set({ defaults: { ...draft.defaults, iou } })} format={(v) => v.toFixed(2)} />
      <Field label="Notes">{(props) => <textarea {...props} rows={2} value={draft.notes} onChange={(e) => set({ notes: e.target.value })} />}</Field>
    </div>
  );
}
