/** Compress panel: geometry (resize or letterbox), output codec with its params, optional colour quantisation, size preview. */
import { useCompressAlgorithms, usePreview } from "../../api/hooks";
import type { CompressFormat, CompressPreviewOut } from "../../api/types";
import { Badge, Select, Switch } from "../../components/ui";
import { jobCompressConfig } from "../../lib/jobRequest";
import { useWorkspace } from "../shell/workspace";
import { ParamsForm, schemaDefaults } from "./ParamsForm";
import type { ParamsSchema } from "./ParamsForm";
import { db, kb, PreviewBlock } from "./PreviewBlock";
import { useSampleImage } from "./useSampleImage";

const CODEC_ID: Record<CompressFormat, string> = { jpg: "jpeg", webp: "webp", avif: "avif", png: "png" };
const FORMATS: CompressFormat[] = ["jpg", "webp", "avif", "png"];

export function CompressCard() {
  const { settings, update } = useWorkspace();
  const compress = settings.preprocess.compress;
  const algos = useCompressAlgorithms();
  const preview = usePreview<CompressPreviewOut>("/preprocess/compress/chain/preview");
  const sample = useSampleImage();
  const set = (patch: Partial<typeof compress>) => update({ preprocess: { ...settings.preprocess, compress: { ...compress, ...patch } } });

  const items = algos.data?.items ?? [];
  const find = (id: string) => items.find((a) => a.id === id);
  const codec = find(CODEC_ID[compress.format]);
  const geometry = compress.geometry === "none" ? undefined : find(compress.geometry);
  const quantize = find("color_quantization");

  const pickFormat = (format: CompressFormat) => set({ format, formatParams: schemaDefaults(find(CODEC_ID[format])?.params_schema as ParamsSchema) });
  const pickGeometry = (value: string) =>
    set({
      geometry: value as typeof compress.geometry,
      geometryParams: value === "none" ? {} : schemaDefaults(find(value)?.params_schema as ParamsSchema),
    });

  return (
    <div className="stack">
      <Switch label="Compress images" checked={compress.enabled} onCheckedChange={(enabled) => set({ enabled })} />
      {compress.enabled && (
        <>
          <div className="field">
            <span className="field-label">Size</span>
            <Select
              aria-label="Size"
              value={compress.geometry}
              onValueChange={pickGeometry}
              options={[
                { value: "none", label: "Keep size" },
                { value: "resize", label: "Resize" },
                { value: "letterbox", label: "Letterbox" },
              ]}
            />
          </div>
          {geometry && <ParamsForm schema={geometry.params_schema as ParamsSchema} values={compress.geometryParams} onChange={(geometryParams) => set({ geometryParams })} />}
          <div className="field">
            <span className="field-label">Format</span>
            <Select
              aria-label="Format"
              value={compress.format}
              onValueChange={(v) => pickFormat(v as CompressFormat)}
              options={FORMATS.map((f) => {
                const algo = find(CODEC_ID[f]);
                return { value: f, label: algo && !algo.available ? `${f.toUpperCase()} (unavailable)` : f.toUpperCase() };
              })}
            />
          </div>
          {codec && !codec.available && <Badge tone="warning">{codec.reason ?? "This codec is not available in this build."}</Badge>}
          {codec && <ParamsForm schema={codec.params_schema as ParamsSchema} values={compress.formatParams} onChange={(formatParams) => set({ formatParams })} />}
          {quantize && (
            <>
              <Switch label="Reduce colours" checked={compress.quantize} onCheckedChange={(on) => set({ quantize: on, quantizeParams: schemaDefaults(quantize.params_schema as ParamsSchema) })} />
              {compress.quantize && <ParamsForm schema={quantize.params_schema as ParamsSchema} values={compress.quantizeParams} onChange={(quantizeParams) => set({ quantizeParams })} />}
            </>
          )}
          <PreviewBlock<CompressPreviewOut>
            sample={sample}
            pending={preview.isPending}
            data={preview.data}
            error={preview.error}
            disabled={!!codec && !codec.available}
            label="Preview size"
            onPreview={(image) => preview.mutate({ image, config: jobCompressConfig(compress) })}
            stats={(d) => (
              <span>
                {kb(d.stats.bytes_before)} to {kb(d.stats.bytes_after)} ({d.stats.ratio.toFixed(2)}x), {d.stats.width_after} x {d.stats.height_after}, PSNR{" "}
                {db(d.stats.psnr_db)}
                {d.stats.ssim != null && `, SSIM ${d.stats.ssim.toFixed(3)}`}, {Math.round(d.stats.encode_ms)} ms
              </span>
            )}
          />
        </>
      )}
    </div>
  );
}
