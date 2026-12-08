/** TanStack Query hooks for the model catalog and downloads. Tokens never pass through the query or mutation cache. */
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { api } from "./client";
import type { CatalogCard, CatalogList, DownloadList, StartOut } from "./types";

export const catalogKeys = { catalog: ["catalog"] as const, card: (id: string) => ["catalog", id] as const, downloads: ["downloads"] as const };

export const isActive = (status: string | null | undefined) => status === "queued" || status === "running";

export function useCatalog() {
  return useQuery({ queryKey: catalogKeys.catalog, queryFn: () => api.get<CatalogList>("/models/catalog", { query: { page_size: 200 } }) });
}

export function useModelCard(id: string | null) {
  return useQuery({ queryKey: catalogKeys.card(id ?? ""), queryFn: () => api.get<CatalogCard>(`/models/catalog/${id}`), enabled: !!id });
}

export function useModelClasses(id: string | null) {
  return useQuery({
    queryKey: ["catalog", id, "classes"],
    queryFn: () => api.get<{ kind: string; names: string[]; suggestions: Record<string, string[]> }>(`/models/catalog/${id}/classes`),
    enabled: !!id,
  });
}

export function useDownloads() {
  return useQuery({
    queryKey: catalogKeys.downloads,
    queryFn: () => api.get<DownloadList>("/downloads"),
    refetchInterval: (query) => (query.state.data?.items.some((d) => isActive(d.status)) ? 1000 : false),
  });
}

export function useRefreshCatalog() {
  const client = useQueryClient();
  return () => {
    void client.invalidateQueries({ queryKey: catalogKeys.catalog });
    void client.invalidateQueries({ queryKey: catalogKeys.downloads });
    void client.invalidateQueries({ queryKey: ["models"] });
  };
}

/** Plain calls, not mutations: the body may carry a token that must not be kept anywhere. */
export const startDownload = (body: { catalog_id: string; accept_license: boolean; token?: string }) =>
  api.post<StartOut>("/downloads", { json: body });
export const resumeDownload = (id: string, token?: string) => api.post<StartOut>(`/downloads/${id}/resume`, { json: token ? { token } : {} });

export function useDownloadControl() {
  const refresh = useRefreshCatalog();
  return useMutation({
    mutationFn: ({ id, action }: { id: string; action: "pause" | "cancel" }) =>
      api.post<void>(`/downloads/${id}/${action}`, { json: action === "cancel" ? { delete_partial: true } : {} }),
    onSuccess: refresh,
  });
}

export function useDeleteDownloaded() {
  const refresh = useRefreshCatalog();
  return useMutation({ mutationFn: (modelId: string) => api.delete<void>(`/models/${modelId}`), onSuccess: refresh });
}
