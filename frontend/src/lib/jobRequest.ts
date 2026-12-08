/** Turns the sidebar and import choices into the `POST /jobs` body. */
import type { JobRequest, JobSettings } from "../api/types";

export function splitSum(settings: JobSettings): number {
  const { train, val, test } = settings.split;
  return Math.round((train + val + test) * 1000) / 1000;
}

type StageSpec = { name: string; config: Record<string, unknown> };

const CODEC_KEY = { jpg: "jpeg", webp: "webp", avif: "avif", png: "png" } as const;

/** The enabled pre-processing stages as stage specs, in run order. Params left empty fall back to the server defaults. */
export function preprocessStages(settings: JobSettings): StageSpec[] {
  const { privacy, enhance, compress, augment } = settings.preprocess;
  const stages: StageSpec[] = [];
  if (privacy.enabled && privacy.targets.length) {
    stages.push({
      name: "privacy",
      config: {
        targets: privacy.targets,
        face: { score_threshold: privacy.faceScore },
        plate: { score_threshold: privacy.plateScore },
        blur: { strength: privacy.strength },
      },
    });
  }
  if (enhance.enabled && enhance.ops.length) {
    stages.push({
      name: "enhance",
      config: { ops: enhance.ops, ...(enhance.onlyIfDark ? { auto: { only_if_dark: true } } : {}) },
    });
  }
  if (compress.enabled) {
    const config = jobCompressConfig(compress);
    stages.push({ name: "compress", config });
  }
  if (augment.enabled && augment.ops.length) {
    stages.push({ name: "augment", config: { seed: augment.seed, ops: augment.ops } });
  }
  return stages;
}

/** The detect stage config of the chosen model source. */
function detectConfig(settings: JobSettings): Record<string, unknown> {
  const { detector, roboflow, confidence } = settings;
  const refine = detector.refine ? { refine: detector.refine } : {};
  if (detector.source !== "roboflow") {
    const id = detector.source === "custom" ? detector.modelId : detector.catalogId;
    const prompts = detector.source === "catalog" ? detector.prompts : [];
    const names = prompts.length ? prompts : detector.classes;
    const perClass = Object.fromEntries(
      Object.entries(detector.perClassConf).filter(([name]) => !names.length || names.includes(name)),
    );
    return {
      model_ref: `${detector.source}:${id ?? ""}`,
      conf: confidence,
      iou: detector.iou,
      ...(prompts.length ? { prompts } : detector.classes.length ? { classes: detector.classes } : {}),
      ...(prompts.length && detector.textConf != null ? { text_conf: detector.textConf } : {}),
      ...(Object.keys(perClass).length ? { per_class_conf: perClass } : {}),
      ...refine,
    };
  }
  const overrides: Record<string, string> = {};
  if (roboflow.workspace) overrides.workspace_name = roboflow.workspace;
  if (roboflow.workflowId) overrides.workflow_id = roboflow.workflowId;
  return { model_ref: "roboflow:default", conf: confidence, ...(Object.keys(overrides).length ? { roboflow: overrides } : {}), ...refine };
}

/** Whether a model is chosen (Roboflow always is; the local sources need a pick). */
export function detectorChosen({ detector }: JobSettings): boolean {
  if (detector.source === "roboflow") return true;
  return !!(detector.source === "custom" ? detector.modelId : detector.catalogId);
}

export function buildJobRequest(settings: JobSettings): JobRequest {
  const { roboflow, split } = settings;
  const request: JobRequest = {
    version: 1,
    name: settings.name || null,
    source: { import_id: settings.importId },
    stages: [
      { name: "validate", config: {} },
      ...preprocessStages(settings),
      { name: "detect", config: detectConfig(settings) },
      { name: "split", config: { train: split.train, val: split.val, test: split.test, seed: split.seed } },
      { name: "export", config: { formats: settings.formats, visualize: settings.visualize, zip: settings.zip } },
    ],
  };
  if (roboflow.apiKey && settings.detector.source === "roboflow") request.roboflow = { api_key: roboflow.apiKey };
  return request;
}

/** The compress stage config for one `PreprocessSettings.compress` value (also the body of the chain preview). */
export function jobCompressConfig(compress: JobSettings["preprocess"]["compress"]): Record<string, unknown> {
  const config: Record<string, unknown> = { format: compress.format, [CODEC_KEY[compress.format]]: compress.formatParams };
  if (compress.geometry !== "none") config[compress.geometry] = compress.geometryParams;
  if (compress.quantize) config.quantize = compress.quantizeParams;
  return config;
}
