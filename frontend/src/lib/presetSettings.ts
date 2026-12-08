/** Turns a stored job definition (a preset) back into the sidebar settings: the inverse of `buildJobRequest`. */
import type { JobSettings, OpStep } from "../api/types";
import { DEFAULT_SETTINGS } from "../features/shell/workspace";

type Config = Record<string, any>;
export interface Definition {
  stages?: { name: string; config?: Config }[];
}

const CODEC_KEY = { jpg: "jpeg", webp: "webp", avif: "avif", png: "png" } as const;

function detectorFrom(config: Config, current: JobSettings): Pick<JobSettings, "detector" | "confidence" | "roboflow"> {
  const [source, id] = String(config.model_ref ?? "roboflow:default").split(":");
  const base = DEFAULT_SETTINGS.detector;
  const detector: JobSettings["detector"] = {
    ...base,
    source: source === "custom" || source === "catalog" ? source : "roboflow",
    modelId: source === "custom" ? (id ?? null) : null,
    catalogId: source === "catalog" ? (id ?? null) : null,
    iou: config.iou ?? base.iou,
    classes: config.classes ?? [],
    perClassConf: config.per_class_conf ?? {},
    prompts: config.prompts ?? [],
    textConf: config.text_conf ?? null,
    refine: config.refine ?? null,
  };
  return {
    detector,
    confidence: config.conf ?? current.confidence,
    // A preset never holds a key; the one typed now stays.
    roboflow: {
      apiKey: current.roboflow.apiKey,
      workspace: config.roboflow?.workspace_name ?? current.roboflow.workspace,
      workflowId: config.roboflow?.workflow_id ?? current.roboflow.workflowId,
    },
  };
}

export function settingsFromDefinition(definition: Definition, current: JobSettings): Partial<JobSettings> {
  const stage = (name: string): Config | undefined => definition.stages?.find((s) => s.name === name)?.config;
  const defaults = DEFAULT_SETTINGS.preprocess;
  const privacy = stage("privacy");
  const enhance = stage("enhance");
  const compress = stage("compress");
  const augment = stage("augment");
  const split = stage("split");
  const output = stage("export");
  const format = (compress?.format ?? defaults.compress.format) as keyof typeof CODEC_KEY;
  const geometry = compress?.resize ? "resize" : compress?.letterbox ? "letterbox" : "none";
  return {
    ...detectorFrom(stage("detect") ?? {}, current),
    preprocess: {
      privacy: privacy
        ? {
            enabled: true,
            targets: privacy.targets ?? defaults.privacy.targets,
            faceScore: privacy.face?.score_threshold ?? defaults.privacy.faceScore,
            plateScore: privacy.plate?.score_threshold ?? defaults.privacy.plateScore,
            strength: privacy.blur?.strength ?? defaults.privacy.strength,
          }
        : defaults.privacy,
      enhance: enhance ? { enabled: true, ops: (enhance.ops ?? []) as OpStep[], onlyIfDark: !!enhance.auto?.only_if_dark } : defaults.enhance,
      compress: compress
        ? {
            enabled: true,
            geometry,
            geometryParams: geometry === "none" ? {} : compress[geometry],
            format,
            formatParams: compress[CODEC_KEY[format]] ?? {},
            quantize: !!compress.quantize,
            quantizeParams: compress.quantize ?? {},
          }
        : defaults.compress,
      augment: augment ? { enabled: true, seed: augment.seed ?? defaults.augment.seed, ops: (augment.ops ?? []) as OpStep[] } : defaults.augment,
    },
    ...(split
      ? { split: { train: split.train, val: split.val, test: split.test, seed: split.seed ?? current.split.seed } }
      : {}),
    ...(output
      ? { formats: output.formats ?? current.formats, visualize: !!output.visualize, zip: output.zip ?? current.zip }
      : {}),
  };
}
