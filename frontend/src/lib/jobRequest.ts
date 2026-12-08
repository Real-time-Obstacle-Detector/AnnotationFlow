/** Turns the sidebar and import choices into the `POST /jobs` body. */
import type { JobRequest, JobSettings } from "../api/types";

export function splitSum(settings: JobSettings): number {
  const { train, val, test } = settings.split;
  return Math.round((train + val + test) * 1000) / 1000;
}

export function buildJobRequest(settings: JobSettings): JobRequest {
  const { roboflow, split } = settings;
  const detectRoboflow: Record<string, string> = {};
  if (roboflow.workspace) detectRoboflow.workspace_name = roboflow.workspace;
  if (roboflow.workflowId) detectRoboflow.workflow_id = roboflow.workflowId;
  const request: JobRequest = {
    version: 1,
    name: settings.name || null,
    source: { import_id: settings.importId },
    stages: [
      { name: "validate", config: {} },
      {
        name: "detect",
        config: {
          model_ref: "roboflow:default",
          conf: settings.confidence,
          ...(Object.keys(detectRoboflow).length ? { roboflow: detectRoboflow } : {}),
        },
      },
      { name: "split", config: { train: split.train, val: split.val, test: split.test, seed: split.seed } },
      { name: "export", config: { formats: settings.formats, visualize: settings.visualize, zip: settings.zip } },
    ],
  };
  if (roboflow.apiKey) request.roboflow = { api_key: roboflow.apiKey };
  return request;
}
