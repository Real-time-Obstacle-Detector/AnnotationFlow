/** Enhance panel: an ordered op chain with per-op params and a chain preview with lightness and contrast stats. */
import { useEnhanceOps, usePreview } from "../../api/hooks";
import type { EnhancePreviewOut } from "../../api/types";
import { Switch } from "../../components/ui";
import { useWorkspace } from "../shell/workspace";
import { OpList } from "./OpList";
import { db, PreviewBlock } from "./PreviewBlock";
import { useSampleImage } from "./useSampleImage";

export function EnhanceCard() {
  const { settings, update } = useWorkspace();
  const enhance = settings.preprocess.enhance;
  const ops = useEnhanceOps();
  const preview = usePreview<EnhancePreviewOut>("/preprocess/enhance/chain/preview");
  const sample = useSampleImage();
  const set = (patch: Partial<typeof enhance>) => update({ preprocess: { ...settings.preprocess, enhance: { ...enhance, ...patch } } });

  return (
    <div className="stack">
      <Switch label="Enhance images" checked={enhance.enabled} onCheckedChange={(enabled) => set({ enabled })} />
      {enhance.enabled && (
        <>
          <OpList catalog={ops.data?.items ?? []} steps={enhance.ops} onChange={(next) => set({ ops: next })} reorder />
          <Switch label="Only dark images" checked={enhance.onlyIfDark} onCheckedChange={(onlyIfDark) => set({ onlyIfDark })} />
          {enhance.ops.some((s) => s.op === "denoise_nlm") && <p className="muted small">Denoising is slow on large images.</p>}
          <PreviewBlock<EnhancePreviewOut>
            sample={sample}
            pending={preview.isPending}
            data={preview.data}
            error={preview.error}
            disabled={!enhance.ops.length}
            label="Preview chain"
            onPreview={(image) =>
              preview.mutate({ image, config: { ops: enhance.ops, ...(enhance.onlyIfDark ? { auto: { only_if_dark: true } } : {}) } })
            }
            stats={(d) => (
              <span>
                {d.stats.skipped
                  ? "Skipped: the image is not dark."
                  : `Lightness ${d.stats.mean_l_before.toFixed(0)} to ${d.stats.mean_l_after.toFixed(0)}, contrast ${d.stats.contrast_before.toFixed(0)} to ${d.stats.contrast_after.toFixed(0)}, PSNR ${db(d.stats.psnr_db)}, ${Math.round(d.stats.ms)} ms`}
              </span>
            )}
          />
        </>
      )}
    </div>
  );
}
