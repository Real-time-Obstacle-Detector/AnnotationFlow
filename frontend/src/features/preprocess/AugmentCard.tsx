/** Augment panel: each op adds a full copy set (or several for variant ops); shows the predicted image count and per-op previews. */
import { useEffect } from "react";

import { useAugmentOpPreview, useAugmentOps, useAugmentPlan } from "../../api/hooks";
import type { AugmentPreviewOut } from "../../api/types";
import { Field, Switch } from "../../components/ui";
import { useWorkspace } from "../shell/workspace";
import { OpList } from "./OpList";
import { PreviewBlock } from "./PreviewBlock";
import { useSampleImage } from "./useSampleImage";

export function AugmentCard() {
  const { settings, update } = useWorkspace();
  const augment = settings.preprocess.augment;
  const ops = useAugmentOps();
  const preview = useAugmentOpPreview();
  const plan = useAugmentPlan();
  const sample = useSampleImage();
  const set = (patch: Partial<typeof augment>) => update({ preprocess: { ...settings.preprocess, augment: { ...augment, ...patch } } });
  const catalog = (ops.data?.items ?? []).map((o) => ({ ...o, hint: o.hint }));

  useEffect(() => {
    if (augment.enabled && augment.ops.length && settings.importId) plan.mutate({ import_id: settings.importId, ops: augment.ops });
    // The plan depends only on the op list and the selected import.
  }, [augment.enabled, augment.ops, settings.importId]);

  return (
    <div className="stack">
      <Switch label="Augment images" checked={augment.enabled} onCheckedChange={(enabled) => set({ enabled })} />
      {augment.enabled && (
        <>
          <p className="muted small">Each operation adds one extra copy of every image. Copies stay in the same split as their source.</p>
          <OpList catalog={catalog} steps={augment.ops} onChange={(next) => set({ ops: next })} />
          <Field label="Seed">
            {(props) => (
              <input {...props} inputMode="numeric" value={augment.seed} onChange={(e) => set({ seed: Number.parseInt(e.target.value, 10) || 0 })} />
            )}
          </Field>
          {plan.data && (
            <p className="small" data-testid="augment-plan">
              {plan.data.images_in} images in, {plan.data.images_out} images out
            </p>
          )}
          {plan.data?.warnings?.map((w) => (
            <p key={w} className="muted small">
              {w}
            </p>
          ))}
          <PreviewBlock<AugmentPreviewOut>
            sample={sample}
            pending={preview.isPending}
            data={preview.data}
            error={preview.error}
            disabled={!augment.ops.length}
            label="Preview first op"
            onPreview={(image) => {
              const first = augment.ops[0];
              if (!first) return;
              plan.reset();
              preview.mutate({ op: first.op, image, params: first.params, seed: augment.seed });
            }}
            stats={(d) => <span>{Math.round(d.stats.ms)} ms, {d.stats.width} x {d.stats.height}</span>}
          />
        </>
      )}
    </div>
  );
}
