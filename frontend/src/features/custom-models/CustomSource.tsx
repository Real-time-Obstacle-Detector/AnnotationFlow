/** Sidebar settings of "Your own model": which model, its runtime, thresholds and the classes to keep. */
import { Boxes } from "lucide-react";
import { useEffect } from "react";

import { useModels } from "../../api/modelHooks";
import { Button, Field, Select, Slider } from "../../components/ui";
import { useWorkspace } from "../shell/workspace";
import { RuntimeNotice } from "./RuntimeInstall";

export function CustomSource() {
  const { settings, update, setTab } = useWorkspace();
  const models = useModels();
  const { detector } = settings;
  const ready = models.data?.items.filter((m) => m.state === "ready" && m.origin !== "catalog") ?? [];
  const model = ready.find((m) => m.id === detector.modelId);

  // Forget a stored choice whose model was removed or can no longer run.
  const gone = !!models.data && !!detector.modelId && !model;
  useEffect(() => {
    if (gone) update({ detector: { ...detector, modelId: null, classes: [] } });
  }, [gone]);

  const toggle = (name: string, on: boolean) => {
    const all = model?.classes ?? [];
    const current = detector.classes.length ? detector.classes : all;
    const next = on ? [...current, name] : current.filter((c) => c !== name);
    // An empty list means "every class", so the last box cannot be unticked.
    if (next.length) update({ detector: { ...detector, classes: next.length === all.length ? [] : next } });
  };

  return (
    <div className="stack">
      {ready.length > 0 ? (
        <Field label="Model">
          {(props) => (
            <Select
              {...props}
              placeholder="Choose a model"
              value={model?.id ?? ""}
              onValueChange={(modelId) => update({ detector: { ...detector, modelId, classes: [] } })}
              options={ready.map((m) => ({ value: m.id, label: m.name }))}
            />
          )}
        </Field>
      ) : (
        <p className="muted small">You have no ready model yet.</p>
      )}
      <Button size="sm" icon={<Boxes size={14} aria-hidden />} onClick={() => setTab("models")}>
        Manage models
      </Button>
      {model && <RuntimeNotice runtime={model.runtime} />}
      <Slider label="Confidence" value={settings.confidence} onValueChange={(confidence) => update({ confidence })} format={(v) => v.toFixed(2)} />
      <Slider label="NMS IoU" value={detector.iou} onValueChange={(iou) => update({ detector: { ...detector, iou } })} format={(v) => v.toFixed(2)} />
      {model && (
        <fieldset className="formats classes-scroll">
          <legend className="field-label">Classes to annotate</legend>
          {model.classes.map((name) => (
            <label key={name} className="check">
              <input type="checkbox" checked={!detector.classes.length || detector.classes.includes(name)} onChange={(e) => toggle(name, e.target.checked)} />
              {name}
            </label>
          ))}
        </fieldset>
      )}
    </div>
  );
}
