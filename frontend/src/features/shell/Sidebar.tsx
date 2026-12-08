/** Left sidebar: model source (Roboflow, ready-made or your own model) and dataset settings (split, seed, formats). */
import { CircleCheck, Cpu, KeyRound, Plug, TriangleAlert, Users } from "lucide-react";
import { useEffect, useState } from "react";

import { useRoboflowConfig, useRoboflowTest } from "../../api/hooks";
import type { ExportFormat } from "../../api/types";
import { Button, Field, Slider, Switch } from "../../components/ui";
import { splitSum } from "../../lib/jobRequest";
import { RoboflowLogo, WalksentryMark } from "../../assets/logos";
import { CatalogSource } from "../catalog/CatalogSource";
import { CustomSource } from "../custom-models/CustomSource";
import { PreprocessSection } from "../preprocess/PreprocessSection";
import { PresetsSection } from "../presets/PresetsSection";
import { useWorkspace } from "./workspace";

const FORMATS: { id: ExportFormat; label: string }[] = [
  { id: "yolo", label: "YOLO" },
  { id: "coco", label: "COCO" },
  { id: "voc", label: "Pascal VOC" },
];

export function Sidebar() {
  return (
    <aside className="sidebar" aria-label="Job settings">
      <ModelSource />
      <PreprocessSection />
      <DatasetSettings />
      <PresetsSection />
    </aside>
  );
}

function ModelSource() {
  const { settings, update } = useWorkspace();
  const config = useRoboflowConfig();
  const test = useRoboflowTest();
  const { roboflow, detector } = settings;
  const select = (source: "roboflow" | "custom" | "catalog") => update({ detector: { ...detector, source } });

  useEffect(() => {
    if (config.data && !settings.roboflow.workspace && !settings.roboflow.workflowId) {
      update({
        roboflow: { ...settings.roboflow, workspace: config.data.workspace_name, workflowId: config.data.workflow_id },
        confidence: config.data.confidence,
      });
    }
  }, [config.data]);

  const keyKnown = !!roboflow.apiKey || !!config.data?.api_key_set;

  return (
    <section className="side-section" aria-labelledby="model-source-h">
      <h2 id="model-source-h" className="side-title">
        Model source
      </h2>
      <div className="source-list" role="radiogroup" aria-label="Model source">
        <label className={`source ${detector.source === "roboflow" ? "source-active" : ""}`}>
          <input type="radio" name="model-source" checked={detector.source === "roboflow"} onChange={() => select("roboflow")} />
          <RoboflowLogo height={18} />
          <span className="source-name">Roboflow online</span>
        </label>
        <label className={`source ${detector.source === "custom" ? "source-active" : ""}`}>
          <input type="radio" name="model-source" checked={detector.source === "custom"} onChange={() => select("custom")} />
          <Cpu size={18} aria-hidden />
          <span className="source-name">Your own model</span>
        </label>
        <label className={`source ${detector.source === "catalog" ? "source-active" : ""}`}>
          <input type="radio" name="model-source" checked={detector.source === "catalog"} onChange={() => select("catalog")} />
          <WalksentryMark height={18} />
          <span className="source-name">Walksentry and open models</span>
        </label>
      </div>
      <p className="muted small source-note">
        {detector.source === "roboflow" ? "Your images are uploaded to Roboflow for annotation." : "Your images stay on this computer."}
      </p>

      {detector.source === "custom" ? <CustomSource /> : detector.source === "catalog" ? <CatalogSource /> : (
      <div className="stack">
        <Field label="API key" hint={config.data?.api_key_set ? "A key is set in .env; leave empty to use it." : "Used for this run only."}>
          {(props) => (
            <div className="input-icon">
              <KeyRound size={16} aria-hidden />
              <input
                {...props}
                type="password"
                autoComplete="off"
                value={roboflow.apiKey}
                onChange={(e) => update({ roboflow: { ...roboflow, apiKey: e.target.value } })}
              />
            </div>
          )}
        </Field>
        <Field label="Workspace">
          {(props) => (
            <input {...props} value={roboflow.workspace} onChange={(e) => update({ roboflow: { ...roboflow, workspace: e.target.value } })} />
          )}
        </Field>
        <Field label="Workflow id">
          {(props) => (
            <input {...props} value={roboflow.workflowId} onChange={(e) => update({ roboflow: { ...roboflow, workflowId: e.target.value } })} />
          )}
        </Field>
        <Slider label="Confidence" value={settings.confidence} onValueChange={(confidence) => update({ confidence })} format={(v) => v.toFixed(2)} />
        <Button
          icon={<Plug size={16} aria-hidden />}
          loading={test.isPending}
          disabled={!keyKnown}
          onClick={() =>
            test.mutate({
              api_key: roboflow.apiKey || undefined,
              workspace_name: roboflow.workspace || undefined,
              workflow_id: roboflow.workflowId || undefined,
            })
          }
        >
          Test connection
        </Button>
        <div aria-live="polite" className="test-result">
          {test.data && (
            <p className="ok">
              <CircleCheck size={16} aria-hidden /> Connected in {test.data.latency_ms} ms
              {test.data.classes_seen.length > 0 && `, saw ${test.data.classes_seen.join(", ")}`}
            </p>
          )}
          {test.error && (
            <p className="bad">
              <TriangleAlert size={16} aria-hidden /> {test.error.message}
            </p>
          )}
        </div>
      </div>
      )}
    </section>
  );
}

function DatasetSettings() {
  const { settings, update } = useWorkspace();
  const [seedText, setSeedText] = useState(String(settings.split.seed));
  const sum = splitSum(settings);
  const setRatio = (key: "train" | "val", value: number) => {
    const split = { ...settings.split, [key]: value };
    const rest = Math.max(0, Math.round((1 - split.train - split.val) * 100) / 100);
    update({ split: { ...split, test: rest } });
  };
  const toggleFormat = (id: ExportFormat, on: boolean) => {
    const next = on ? [...settings.formats, id] : settings.formats.filter((f) => f !== id);
    if (next.length) update({ formats: FORMATS.map((f) => f.id).filter((f) => next.includes(f)) });
  };

  return (
    <section className="side-section" aria-labelledby="dataset-h">
      <h2 id="dataset-h" className="side-title">
        Dataset
      </h2>
      <div className="stack">
        <Slider label="Train" value={settings.split.train} onValueChange={(v) => setRatio("train", v)} step={0.05} format={(v) => `${Math.round(v * 100)}%`} />
        <Slider label="Validation" value={settings.split.val} onValueChange={(v) => setRatio("val", v)} step={0.05} format={(v) => `${Math.round(v * 100)}%`} />
        <p className="muted small" data-testid="test-share">
          Test: {Math.round(settings.split.test * 100)}%{sum !== 1 && " (ratios must add up to 100%)"}
        </p>
        <Field label="Seed">
          {(props) => (
            <input
              {...props}
              inputMode="numeric"
              value={seedText}
              onChange={(e) => {
                setSeedText(e.target.value);
                const n = Number.parseInt(e.target.value, 10);
                if (Number.isFinite(n)) update({ split: { ...settings.split, seed: n } });
              }}
            />
          )}
        </Field>
        <fieldset className="formats">
          <legend className="field-label">
            <Users size={14} aria-hidden /> Output formats
          </legend>
          {FORMATS.map((format) => (
            <label key={format.id} className="check">
              <input
                type="checkbox"
                checked={settings.formats.includes(format.id)}
                onChange={(e) => toggleFormat(format.id, e.target.checked)}
              />
              {format.label}
            </label>
          ))}
        </fieldset>
        <Switch label="Save images with boxes drawn" checked={settings.visualize} onCheckedChange={(visualize) => update({ visualize })} />
        <Switch label="Build ZIP files" checked={settings.zip} onCheckedChange={(zip) => update({ zip })} />
      </div>
    </section>
  );
}
