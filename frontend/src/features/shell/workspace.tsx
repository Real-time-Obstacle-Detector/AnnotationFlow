/** App-wide choices: the selected import, detector and dataset settings, the open job and the active tab. */
import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";

import type { JobSettings, PreprocessSettings } from "../../api/types";

export type MainTab = "import" | "run" | "results" | "models";

interface Workspace {
  settings: JobSettings;
  update: (patch: Partial<JobSettings>) => void;
  jobId: string | null;
  openJob: (id: string | null) => void;
  tab: MainTab;
  setTab: (tab: MainTab) => void;
}

const STORAGE_KEY = "annotationflow.workspace.v1";

export const DEFAULT_PREPROCESS: PreprocessSettings = {
  privacy: { enabled: false, targets: ["face", "plate"], faceScore: 0.6, plateScore: 0.8, strength: 1 },
  enhance: { enabled: false, ops: [], onlyIfDark: false },
  compress: {
    enabled: false,
    geometry: "none",
    geometryParams: {},
    format: "jpg",
    formatParams: {},
    quantize: false,
    quantizeParams: {},
  },
  augment: { enabled: false, seed: 42, ops: [] },
};

export const DEFAULT_SETTINGS: JobSettings = {
  detector: { source: "roboflow", modelId: null, catalogId: null, iou: 0.7, classes: [], perClassConf: {}, prompts: [], textConf: null, refine: null },
  importId: null,
  name: "",
  roboflow: { apiKey: "", workspace: "", workflowId: "" },
  confidence: 0.4,
  split: { train: 0.7, val: 0.2, test: 0.1, seed: 42 },
  formats: ["yolo"],
  visualize: false,
  zip: true,
  preprocess: DEFAULT_PREPROCESS,
};

function load(): { settings: JobSettings; jobId: string | null } {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const saved = JSON.parse(raw) as { settings?: Partial<JobSettings>; jobId?: string | null };
      return {
        settings: {
          ...DEFAULT_SETTINGS,
          ...saved.settings,
          detector: { ...DEFAULT_SETTINGS.detector, ...saved.settings?.detector },
          // The API key is never stored.
          roboflow: { ...DEFAULT_SETTINGS.roboflow, ...saved.settings?.roboflow, apiKey: "" },
          preprocess: {
            privacy: { ...DEFAULT_PREPROCESS.privacy, ...saved.settings?.preprocess?.privacy },
            enhance: { ...DEFAULT_PREPROCESS.enhance, ...saved.settings?.preprocess?.enhance },
            compress: { ...DEFAULT_PREPROCESS.compress, ...saved.settings?.preprocess?.compress },
            augment: { ...DEFAULT_PREPROCESS.augment, ...saved.settings?.preprocess?.augment },
          },
        },
        jobId: saved.jobId ?? null,
      };
    }
  } catch {
    /* ignore corrupt storage */
  }
  return { settings: DEFAULT_SETTINGS, jobId: null };
}

const Context = createContext<Workspace | null>(null);

export function WorkspaceProvider({ children, initial }: { children: ReactNode; initial?: Partial<JobSettings> }) {
  const [state] = useState(load);
  const [settings, setSettings] = useState<JobSettings>({ ...state.settings, ...initial });
  const [jobId, setJobId] = useState<string | null>(state.jobId);
  const [tab, setTab] = useState<MainTab>(state.jobId ? "run" : "import");

  useEffect(() => {
    const safe = { ...settings, roboflow: { ...settings.roboflow, apiKey: "" } };
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify({ settings: safe, jobId }));
    } catch {
      /* storage full or blocked */
    }
  }, [settings, jobId]);

  const update = useCallback((patch: Partial<JobSettings>) => setSettings((s) => ({ ...s, ...patch })), []);
  const openJob = useCallback((id: string | null) => setJobId(id), []);

  const value = useMemo(() => ({ settings, update, jobId, openJob, tab, setTab }), [settings, update, jobId, openJob, tab]);
  return <Context.Provider value={value}>{children}</Context.Provider>;
}

export function useWorkspace(): Workspace {
  const value = useContext(Context);
  if (!value) throw new Error("useWorkspace must be used inside WorkspaceProvider");
  return value;
}
