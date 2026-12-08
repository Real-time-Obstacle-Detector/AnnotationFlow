/** Friendly names for the generated OpenAPI schemas. */
import type { components } from "./schema";

type S = components["schemas"];

export type JobOut = S["JobOut"];
export type JobCreated = S["JobCreated"];
export type JobRequest = S["JobRequest"];
export type PlanResult = S["PlanResult"];
export type ImportOut = S["ImportOut"];
export type ImportAccepted = S["ImportAccepted"];
export type ImportFileOut = S["ImportFileOut"];
export type ImportReport = S["ImportReport"];
export type LogRecord = S["LogRecord"];
export type TagCount = S["TagCount"];
export type StatsOut = S["StatsOut"];
export type OutputsOut = S["OutputsOut"];
export type RoboflowConfigOut = S["RoboflowConfigOut"];
export type RoboflowTestOut = S["RoboflowTestOut"];
export type LogFile = S["LogFile"];
export type TargetOut = S["TargetOut"];
export type TargetsOut = S["TargetsOut"];
export type PrivacyPreviewOut = S["PrivacyPreviewOut"];
export type EnhanceOpOut = S["EnhanceOpOut"];
export type EnhancePreviewOut = S["EnhancePreviewOut"];
export type AlgorithmOut = S["AlgorithmOut"];
export type CompressPreviewOut = S["CompressPreviewOut"];
export type AugmentOpOut = S["AugmentOpOut"];
export type AugmentPreviewOut = S["AugmentPreviewOut"];
export type AugmentPlanOut = S["AugmentPlanOut"];

export type ModelOut = S["ModelOut"];
export type ModelList = S["ModelList"];
export type InspectOut = S["InspectOut"];
export type RegisterOut = S["RegisterOut"];
export type AdapterSummary = S["AdapterSummary"];
export type FsListing = S["FsListing"];
export type RuntimeOut = S["RuntimeOut"];
export type RuntimeList = S["RuntimeList"];
export type InstallAccepted = S["InstallAccepted"];
export type DetectPreviewOut = S["DetectOneOut"];

export type CatalogItem = S["CatalogItem"];
export type CatalogList = S["CatalogList"];
export type CatalogCard = S["CatalogCard"];
export type DownloadOut = S["ModelDownloadOut"];
export type DownloadList = S["DownloadList"];
export type StartOut = S["StartOut"];

export type PresetList = S["PresetList"];
export type PresetOut = S["PresetOut"];
export type ExportStarted = S["ExportStarted"];
export type ExportStatus = S["ExportStatus"];

export type Page<T> = { items: T[]; page: number; page_size: number; total: number; total_pages: number };

export type ExportFormat = "yolo" | "coco" | "voc";
export type JobStatus = "queued" | "running" | "completed" | "failed" | "cancelled";

export const TERMINAL_JOB: readonly string[] = ["completed", "failed", "cancelled"];
export const isJobTerminal = (status: string | undefined): boolean => !!status && TERMINAL_JOB.includes(status);

/** Stages shown in the stepper, in run order. */
export const STAGES = ["import", "validate", "detect", "split", "export"] as const;
export type StageName = (typeof STAGES)[number];

/** Pre-processing stages that may sit between validate and detect, in run order. */
export const PRE_STAGES = ["privacy", "enhance", "compress", "augment"] as const;
export type PreStageName = (typeof PRE_STAGES)[number];

/** One op of the enhance or augment list with its parameters. */
export interface OpStep {
  op: string;
  params: Record<string, unknown>;
}

export type PrivacyTarget = "face" | "plate";
export type CompressFormat = "jpg" | "webp" | "avif" | "png";

export interface PreprocessSettings {
  privacy: { enabled: boolean; targets: PrivacyTarget[]; faceScore: number; plateScore: number; strength: number };
  enhance: { enabled: boolean; ops: OpStep[]; onlyIfDark: boolean };
  compress: {
    enabled: boolean;
    geometry: "none" | "resize" | "letterbox";
    geometryParams: Record<string, unknown>;
    format: CompressFormat;
    formatParams: Record<string, unknown>;
    quantize: boolean;
    quantizeParams: Record<string, unknown>;
  };
  augment: { enabled: boolean; seed: number; ops: OpStep[] };
}

export interface SplitRatios {
  train: number;
  val: number;
  test: number;
  seed: number;
}

/** Which model annotates the images. The custom fields are ignored while Roboflow is selected. */
export interface DetectorChoice {
  source: "roboflow" | "custom" | "catalog";
  modelId: string | null;
  /** Chosen ready-made model (`source: "catalog"`). */
  catalogId: string | null;
  /** Higher threshold per class name; classes without one use the global confidence. */
  perClassConf: Record<string, number>;
  /** Objects typed for an open-vocabulary model; empty for closed-set models. */
  prompts: string[];
  /** Grounding DINO's text threshold. */
  textConf: number | null;
  /** Catalog id of a SAM model that tightens the boxes, or null. */
  refine: string | null;
  iou: number;
  /** Empty keeps every class of the model. */
  classes: string[];
}

export interface JobSettings {
  detector: DetectorChoice;
  importId: string | null;
  name: string;
  roboflow: { apiKey: string; workspace: string; workflowId: string };
  confidence: number;
  split: SplitRatios;
  formats: ExportFormat[];
  visualize: boolean;
  zip: boolean;
  preprocess: PreprocessSettings;
}
