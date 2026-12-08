/** TanStack Query hooks for the backend routes. */
import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { api } from "./client";
import type {
  AlgorithmOut,
  AugmentOpOut,
  AugmentPlanOut,
  AugmentPreviewOut,
  EnhanceOpOut,
  ImportAccepted,
  ImportFileOut,
  ImportOut,
  JobCreated,
  JobOut,
  JobRequest,
  LogFile,
  LogRecord,
  OutputsOut,
  Page,
  PlanResult,
  RoboflowConfigOut,
  RoboflowTestOut,
  StatsOut,
  TagCount,
  TargetsOut,
} from "./types";
import { isJobTerminal } from "./types";

export const keys = {
  imports: ["imports"] as const,
  import: (id: string) => ["imports", id] as const,
  importFiles: (id: string, page: number) => ["imports", id, "files", page] as const,
  job: (id: string) => ["jobs", id] as const,
  logs: (id: string, params: unknown) => ["jobs", id, "logs", params] as const,
  tags: (id: string) => ["jobs", id, "tags"] as const,
  stats: (id: string) => ["jobs", id, "stats"] as const,
  outputs: (id: string) => ["jobs", id, "outputs"] as const,
};

export function useRoboflowConfig() {
  return useQuery({ queryKey: ["roboflow-config"], queryFn: () => api.get<RoboflowConfigOut>("/sources/roboflow/config") });
}

export function useRoboflowTest() {
  return useMutation({
    mutationFn: (body: { api_key?: string; workspace_name?: string; workflow_id?: string }) =>
      api.post<RoboflowTestOut>("/sources/roboflow/test", { json: body }),
  });
}

export function useImports() {
  return useQuery({
    queryKey: keys.imports,
    queryFn: () => api.get<Page<ImportOut>>("/imports", { query: { page_size: 100 } }),
    refetchInterval: (query) =>
      query.state.data?.items.some((i) => i.status === "queued" || i.status === "running") ? 1500 : false,
  });
}

export function useImportFiles(importId: string | null, page: number, enabled = true) {
  return useQuery({
    queryKey: keys.importFiles(importId ?? "", page),
    queryFn: () => api.get<Page<ImportFileOut>>(`/imports/${importId}/files`, { query: { page, page_size: 24 } }),
    enabled: enabled && !!importId,
    placeholderData: keepPreviousData,
  });
}

function useImportMutation<V>(run: (value: V) => Promise<ImportAccepted>) {
  const client = useQueryClient();
  return useMutation({ mutationFn: run, onSuccess: () => client.invalidateQueries({ queryKey: keys.imports }) });
}

export function useUploadImport() {
  return useImportMutation(({ files, name }: { files: File[]; name?: string }) => {
    const form = new FormData();
    files.forEach((file) => form.append("files", file, file.name));
    if (name) form.append("name", name);
    return api.post<ImportAccepted>("/imports/upload", { form });
  });
}

export function useFolderImport() {
  return useImportMutation((body: { path: string; recursive: boolean; mode: "copy" | "reference"; name?: string }) =>
    api.post<ImportAccepted>("/imports/folder", { json: body }),
  );
}

export function useArchiveImport() {
  return useImportMutation(({ file, path, name }: { file?: File; path?: string; name?: string }) => {
    if (file) {
      const form = new FormData();
      form.append("file", file, file.name);
      if (name) form.append("name", name);
      return api.post<ImportAccepted>("/imports/archive", { form });
    }
    return api.post<ImportAccepted>("/imports/archive", { json: { path, name } });
  });
}

export interface VideoOptions {
  file?: File;
  path?: string;
  every_n?: number;
  frames_per_second?: number;
  max_frames?: number;
  dedupe_threshold?: number;
  name?: string;
}

export function useVideoImport() {
  return useImportMutation(({ file, ...options }: VideoOptions) => {
    if (file) {
      const form = new FormData();
      form.append("file", file, file.name);
      for (const [key, value] of Object.entries(options)) if (value !== undefined && value !== "") form.append(key, String(value));
      return api.post<ImportAccepted>("/imports/video", { form });
    }
    return api.post<ImportAccepted>("/imports/video", { json: options });
  });
}

export function useGdriveImport() {
  return useImportMutation((body: { url: string; name?: string }) => api.post<ImportAccepted>("/imports/gdrive", { json: body }));
}

export function useDeleteImport() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => api.delete<void>(`/imports/${id}`),
    onSuccess: () => client.invalidateQueries({ queryKey: keys.imports }),
  });
}

export function usePlan() {
  return useMutation({ mutationFn: (body: JobRequest) => api.post<PlanResult>("/jobs/plan", { json: body }) });
}

export function useCreateJob() {
  return useMutation({ mutationFn: (body: JobRequest) => api.post<JobCreated>("/jobs", { json: body }) });
}

export function useJob(jobId: string | null) {
  return useQuery({
    queryKey: keys.job(jobId ?? ""),
    queryFn: () => api.get<JobOut>(`/jobs/${jobId}`),
    enabled: !!jobId,
    refetchInterval: (query) => (query.state.data && isJobTerminal(query.state.data.status) ? false : 4000),
  });
}

export function useCancelJob() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => api.post<{ status: string }>(`/jobs/${id}/cancel`),
    onSuccess: (_data, id) => client.invalidateQueries({ queryKey: keys.job(id) }),
  });
}

export function useRetryJob() {
  return useMutation({
    mutationFn: ({ id, apiKey }: { id: string; apiKey?: string }) =>
      api.post<JobCreated>(`/jobs/${id}/retry`, { json: apiKey ? { roboflow: { api_key: apiKey } } : {} }),
  });
}

export interface LogQuery {
  tags: string[];
  level?: string;
  q?: string;
  image?: string;
  stage?: string;
  page: number;
  pageSize: number;
}

export function useJobLogs(jobId: string | null, query: LogQuery, live: boolean) {
  return useQuery({
    queryKey: keys.logs(jobId ?? "", query),
    queryFn: () =>
      api.get<Page<LogRecord>>(`/jobs/${jobId}/logs`, {
        query: {
          tag: query.tags,
          level: query.level,
          q: query.q,
          image: query.image,
          stage: query.stage,
          page: query.page,
          page_size: query.pageSize,
          order: "asc",
        },
      }),
    enabled: !!jobId,
    placeholderData: keepPreviousData,
    refetchInterval: live ? 2000 : false,
  });
}

export function useLogTags(jobId: string | null, live: boolean) {
  return useQuery({
    queryKey: keys.tags(jobId ?? ""),
    queryFn: () => api.get<{ tags: TagCount[] }>(`/jobs/${jobId}/logs/tags`),
    enabled: !!jobId,
    refetchInterval: live ? 3000 : false,
  });
}

export function useStats(jobId: string | null, live: boolean) {
  return useQuery({
    queryKey: keys.stats(jobId ?? ""),
    queryFn: () => api.get<StatsOut>(`/jobs/${jobId}/stats`),
    enabled: !!jobId,
    refetchInterval: live ? 3000 : false,
  });
}

export function useOutputs(jobId: string | null, enabled: boolean) {
  return useQuery({
    queryKey: keys.outputs(jobId ?? ""),
    queryFn: () => api.get<OutputsOut>(`/jobs/${jobId}/outputs`),
    enabled: !!jobId && enabled,
    refetchInterval: (query) => (query.state.data?.export_state === "running" ? 1500 : false),
  });
}

export function useReExport(jobId: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (body: { formats: string[]; visualize: boolean; zip: boolean }) =>
      api.post<{ job_id: string; status: string }>(`/jobs/${jobId}/re-export`, { json: body }),
    onSuccess: () => client.invalidateQueries({ queryKey: keys.outputs(jobId) }),
  });
}

export function useLogFiles(jobId: string | null, live: boolean) {
  return useQuery({
    queryKey: ["jobs", jobId ?? "", "log-files"],
    queryFn: () => api.get<{ files: LogFile[] }>(`/jobs/${jobId}/logs/files`),
    enabled: !!jobId,
    refetchInterval: live ? 5000 : false,
  });
}

/* Pre-processing: op listings, previews and the model download. */

export function usePrivacyTargets() {
  return useQuery({
    queryKey: ["preprocess", "privacy", "targets"],
    queryFn: () => api.get<TargetsOut>("/preprocess/privacy/targets"),
    refetchInterval: (query) => (query.state.data?.items.some((t) => t.state === "downloading") ? 1500 : false),
  });
}

export function useDownloadPrivacyModels() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (targets: string[]) => api.post<unknown>("/preprocess/privacy/models/download", { json: { confirm: true, targets } }),
    onSuccess: () => client.invalidateQueries({ queryKey: ["preprocess", "privacy", "targets"] }),
  });
}

export function useEnhanceOps() {
  return useQuery({
    queryKey: ["preprocess", "enhance", "ops"],
    queryFn: () => api.get<{ items: EnhanceOpOut[] }>("/preprocess/enhance/ops"),
    staleTime: Infinity,
  });
}

export function useCompressAlgorithms() {
  return useQuery({
    queryKey: ["preprocess", "compress", "algorithms"],
    queryFn: () => api.get<{ items: AlgorithmOut[] }>("/preprocess/compress/algorithms"),
    staleTime: Infinity,
  });
}

export function useAugmentOps() {
  return useQuery({
    queryKey: ["preprocess", "augment", "ops"],
    queryFn: () => api.get<{ items: AugmentOpOut[] }>("/preprocess/augment/ops"),
    staleTime: Infinity,
  });
}

/** POST a preview body; the result carries the before/after URLs and stats. */
export function usePreview<T>(path: string) {
  return useMutation({ mutationFn: (body: unknown) => api.post<T>(path, { json: body }) });
}

export function useAugmentPlan() {
  return useMutation({
    mutationFn: (body: { import_id: string; ops: { op: string; params: Record<string, unknown> }[] }) =>
      api.post<AugmentPlanOut>("/preprocess/augment/plan", { json: body }),
  });
}

export function useAugmentOpPreview() {
  return useMutation({
    mutationFn: ({ op, ...body }: { op: string; image: { import_id: string; file_id: string }; params: Record<string, unknown>; seed: number }) =>
      api.post<AugmentPreviewOut>(`/preprocess/augment/ops/${op}/preview`, { json: body }),
  });
}
