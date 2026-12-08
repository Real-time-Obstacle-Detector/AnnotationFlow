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

export type Page<T> = { items: T[]; page: number; page_size: number; total: number; total_pages: number };

export type ExportFormat = "yolo" | "coco" | "voc";
export type JobStatus = "queued" | "running" | "completed" | "failed" | "cancelled";

export const TERMINAL_JOB: readonly string[] = ["completed", "failed", "cancelled"];
export const isJobTerminal = (status: string | undefined): boolean => !!status && TERMINAL_JOB.includes(status);

/** Stages shown in the stepper, in run order. */
export const STAGES = ["import", "validate", "detect", "split", "export"] as const;
export type StageName = (typeof STAGES)[number];

export interface SplitRatios {
  train: number;
  val: number;
  test: number;
  seed: number;
}

export interface JobSettings {
  importId: string | null;
  name: string;
  roboflow: { apiKey: string; workspace: string; workflowId: string };
  confidence: number;
  split: SplitRatios;
  formats: ExportFormat[];
  visualize: boolean;
  zip: boolean;
}
