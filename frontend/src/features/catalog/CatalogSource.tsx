/** Sidebar settings of "Walksentry and open models": the chosen model, its state and the browser button. */
import { Search } from "lucide-react";
import { useState } from "react";

import { useModelCard } from "../../api/catalogHooks";
import { Button, Slider } from "../../components/ui";
import { RuntimeNotice } from "../custom-models/RuntimeInstall";
import { useWorkspace } from "../shell/workspace";
import { ModelBrowserDialog } from "./ModelBrowserDialog";
import { RefineSetting } from "./RefineSetting";
import { LicenseBadge } from "./shared";

export function CatalogSource() {
  const { settings, update } = useWorkspace();
  const { detector } = settings;
  const card = useModelCard(detector.catalogId);
  const [browsing, setBrowsing] = useState(false);
  const model = card.data;

  return (
    <div className="stack">
      {model ? (
        <div className="chosen">
          <strong>{model.name}</strong>
          <span className="inline">
            <LicenseBadge license={model.license} />
            <span className="small muted">{detector.prompts.length || detector.classes.length || model.classes.length} objects</span>
          </span>
          {model.state !== "ready" && <p className="warn">This model is not downloaded.</p>}
        </div>
      ) : (
        <p className="muted small">No model chosen yet.</p>
      )}
      <Button size="sm" icon={<Search size={14} aria-hidden />} onClick={() => setBrowsing(true)}>
        Choose a model
      </Button>
      {model && <RuntimeNotice runtime={model.runtime} />}
      <Slider label="Confidence" value={settings.confidence} onValueChange={(confidence) => update({ confidence })} format={(v) => v.toFixed(2)} />
      <Slider label="NMS IoU" value={detector.iou} onValueChange={(iou) => update({ detector: { ...detector, iou } })} format={(v) => v.toFixed(2)} />
      <RefineSetting onBrowse={() => setBrowsing(true)} />
      {browsing && <ModelBrowserDialog onClose={() => setBrowsing(false)} />}
    </div>
  );
}
