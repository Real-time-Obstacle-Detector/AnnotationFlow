/** TanStack Query hooks for custom models, runtime envs, the folder picker and one-image tests. */
import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { api } from "./client";
import type {
  AdapterSummary,
  DetectPreviewOut,
  FsListing,
  InspectOut,
  InstallAccepted,
  ModelList,
  ModelOut,
  RegisterOut,
  RuntimeList,
} from "./types";

export const modelKeys = { models: ["models"] as const, runtimes: ["runtimes"] as const };

export function useModels() {
  return useQuery({
    queryKey: modelKeys.models,
    queryFn: () => api.get<ModelList>("/models/installed"),
    refetchInterval: (query) => (query.state.data?.items.some((m) => m.state === "copying") ? 1500 : false),
  });
}

export function useRuntimes() {
  return useQuery({
    queryKey: modelKeys.runtimes,
    queryFn: () => api.get<RuntimeList>("/runtimes"),
    refetchInterval: (query) => (query.state.data?.items.some((r) => r.status === "installing") ? 3000 : false),
  });
}

/** Refresh everything that depends on the installed models and envs. */
export function useRefreshModels() {
  const client = useQueryClient();
  return () => {
    void client.invalidateQueries({ queryKey: modelKeys.models });
    void client.invalidateQueries({ queryKey: modelKeys.runtimes });
  };
}

export function useInstallRuntime() {
  const refresh = useRefreshModels();
  return useMutation({
    mutationFn: (name: string) => api.post<InstallAccepted>(`/runtimes/${name}/install`, { json: { accelerator: "auto" } }),
    onSuccess: refresh,
  });
}

export function useRemoveRuntime() {
  const refresh = useRefreshModels();
  return useMutation({ mutationFn: (name: string) => api.delete<void>(`/runtimes/${name}`), onSuccess: refresh });
}

export function useFsList(path: string | null, enabled: boolean) {
  return useQuery({
    queryKey: ["fs", path],
    queryFn: () => api.get<FsListing>("/fs/list", { query: { path } }),
    enabled,
    placeholderData: keepPreviousData,
  });
}

export function useUploadModel() {
  return useMutation({
    mutationFn: (file: File) => {
      const form = new FormData();
      form.append("file", file, file.name);
      return api.post<{ path: string; size_bytes: number }>("/models/custom/upload", { form });
    },
  });
}

export interface InspectInput {
  path: string;
  framework_hint?: string | null;
  adapter_path?: string | null;
  deep?: boolean;
}

export function useInspect() {
  return useMutation({ mutationFn: (body: InspectInput) => api.post<InspectOut>("/models/custom/inspect", { json: body }) });
}

export interface RegisterInput {
  path: string;
  link_mode: "copy" | "link";
  spec: Record<string, unknown>;
  adapter_path?: string | null;
  adapter_trust?: { sha256: string; confirmed: boolean } | null;
  trust_code?: boolean;
}

export function useRegisterModel() {
  const refresh = useRefreshModels();
  return useMutation({
    mutationFn: (body: RegisterInput) => api.post<RegisterOut>("/models/custom", { json: body }),
    onSuccess: refresh,
  });
}

export function useModelSpec(modelId: string | null) {
  return useQuery({
    queryKey: ["model-spec", modelId],
    queryFn: () => api.get<{ spec: Record<string, unknown> }>(`/models/custom/${modelId}/spec`),
    enabled: !!modelId,
    gcTime: 0,
  });
}

export function useSaveSpec() {
  const refresh = useRefreshModels();
  return useMutation({
    mutationFn: ({ modelId, spec }: { modelId: string; spec: Record<string, unknown> }) =>
      api.put<{ spec: Record<string, unknown> }>(`/models/custom/${modelId}/spec`, { json: { spec } }),
    onSuccess: refresh,
  });
}

export function useParseSpec() {
  return useMutation({
    mutationFn: (file: File) => {
      const form = new FormData();
      form.append("file", file, file.name);
      return api.post<{ spec: Record<string, unknown> }>("/models/custom/spec/parse", { form });
    },
  });
}

export function useRemoveModel() {
  const refresh = useRefreshModels();
  return useMutation({ mutationFn: (id: string) => api.delete<void>(`/models/${id}`), onSuccess: refresh });
}

export function useModelAdapter(modelId: string | null) {
  return useQuery({
    queryKey: ["model-adapter", modelId],
    queryFn: () => api.get<AdapterSummary>(`/models/custom/${modelId}/adapter`),
    enabled: !!modelId,
    gcTime: 0,
  });
}

export function useVerifyModel() {
  const refresh = useRefreshModels();
  return useMutation({
    mutationFn: ({ modelId, ...body }: { modelId: string; accept_changes: boolean; trust_code?: boolean; adapter_trust?: { sha256: string; confirmed: boolean } }) =>
      api.post<ModelOut>(`/models/${modelId}/verify`, { json: body }),
    onSuccess: refresh,
  });
}

export function useTestModel(modelId: string) {
  return useMutation({
    mutationFn: ({ file, image, conf }: { file?: File; image?: { import_id: string; file_id: string }; conf: number }) => {
      if (file) {
        const form = new FormData();
        form.append("file", file, file.name);
        form.append("params", JSON.stringify({ conf }));
        return api.post<DetectPreviewOut>(`/models/${modelId}/test`, { form });
      }
      return api.post<DetectPreviewOut>(`/models/${modelId}/test`, { json: { ...image, params: { conf } } });
    },
  });
}
