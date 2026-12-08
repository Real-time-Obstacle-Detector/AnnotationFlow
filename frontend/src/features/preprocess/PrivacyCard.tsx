/** Privacy panel: face and plate blur with threshold sliders, model download with confirmation, and a boxes preview. */
import { Download, ShieldCheck } from "lucide-react";
import { useState } from "react";

import { useDownloadPrivacyModels, usePreview, usePrivacyTargets } from "../../api/hooks";
import type { PrivacyPreviewOut, PrivacyTarget } from "../../api/types";
import { Badge, Button, Dialog, Slider, Switch } from "../../components/ui";
import { useWorkspace } from "../shell/workspace";
import { PreviewBlock } from "./PreviewBlock";
import { useSampleImage } from "./useSampleImage";

const TARGETS: { id: PrivacyTarget; label: string }[] = [
  { id: "face", label: "Faces" },
  { id: "plate", label: "Licence plates" },
];

export function PrivacyCard() {
  const { settings, update } = useWorkspace();
  const privacy = settings.preprocess.privacy;
  const targets = usePrivacyTargets();
  const download = useDownloadPrivacyModels();
  const preview = usePreview<PrivacyPreviewOut>("/preprocess/privacy/preview");
  const sample = useSampleImage();
  const [confirming, setConfirming] = useState(false);

  const set = (patch: Partial<typeof privacy>) => update({ preprocess: { ...settings.preprocess, privacy: { ...privacy, ...patch } } });
  const toggle = (id: PrivacyTarget, on: boolean) => set({ targets: on ? [...privacy.targets, id] : privacy.targets.filter((t) => t !== id) });
  const items = targets.data?.items ?? [];
  const missing = items.filter((t) => privacy.targets.includes(t.id) && t.state !== "ready");
  const downloading = items.some((t) => t.state === "downloading");

  return (
    <div className="stack">
      <Switch label="Blur faces and plates" checked={privacy.enabled} onCheckedChange={(enabled) => set({ enabled })} />
      {privacy.enabled && (
        <>
          <fieldset className="formats">
            <legend className="field-label">Blur</legend>
            {TARGETS.map((t) => (
              <label key={t.id} className="check">
                <input type="checkbox" checked={privacy.targets.includes(t.id)} onChange={(e) => toggle(t.id, e.target.checked)} />
                {t.label}
              </label>
            ))}
          </fieldset>
          <Slider label="Face threshold" min={0.05} max={1} value={privacy.faceScore} onValueChange={(faceScore) => set({ faceScore })} format={(v) => v.toFixed(2)} />
          <Slider label="Plate threshold" min={0.05} max={1} value={privacy.plateScore} onValueChange={(plateScore) => set({ plateScore })} format={(v) => v.toFixed(2)} />
          <Slider label="Blur strength" min={0.1} max={3} step={0.1} value={privacy.strength} onValueChange={(strength) => set({ strength })} format={(v) => v.toFixed(1)} />
          <ul className="model-list" aria-label="Detection models">
            {items.map((t) => (
              <li key={t.id}>
                <span>{t.title}</span>
                <Badge tone={t.state === "ready" ? "success" : t.state === "downloading" ? "accent" : "warning"}>{t.state.replace("_", " ")}</Badge>
              </li>
            ))}
          </ul>
          {missing.length > 0 && (
            <Button icon={<Download size={16} aria-hidden />} loading={downloading || download.isPending} onClick={() => setConfirming(true)}>
              Get models
            </Button>
          )}
          <p className="muted small">{targets.data?.note}</p>
          <PreviewBlock<PrivacyPreviewOut>
            sample={sample}
            pending={preview.isPending}
            data={preview.data}
            error={preview.error}
            disabled={missing.length > 0}
            label="Preview boxes"
            onPreview={(image) =>
              preview.mutate({
                image,
                config: {
                  targets: privacy.targets,
                  face: { score_threshold: privacy.faceScore },
                  plate: { score_threshold: privacy.plateScore },
                  blur: { strength: privacy.strength },
                },
              })
            }
            stats={(d) => (
              <span>
                <ShieldCheck size={14} aria-hidden /> {d.stats.faces} faces, {d.stats.plates} plates, {Math.round(d.stats.ms)} ms
              </span>
            )}
          />
        </>
      )}
      <Dialog
        open={confirming}
        onOpenChange={setConfirming}
        title="Download detection models"
        description="The weights are fetched once from Hugging Face and stored on this machine. Their checksum is recorded at the first download."
        footer={
          <>
            <Button onClick={() => setConfirming(false)}>Cancel</Button>
            <Button
              variant="primary"
              onClick={() => {
                download.mutate(missing.map((t) => t.id));
                setConfirming(false);
              }}
            >
              Download
            </Button>
          </>
        }
      >
        <ul className="plain-list">
          {missing.map((t) => (
            <li key={t.id}>
              {t.title}: {t.license} licence, {t.download_url}
            </li>
          ))}
        </ul>
      </Dialog>
    </div>
  );
}
