/** "Export to ONNX" (D19): starts the export and reports when the new model appears under My models. */
import { useMutation, useQuery } from "@tanstack/react-query";
import { FileOutput } from "lucide-react";
import { useEffect } from "react";

import { api } from "../../api/client";
import { useRefreshModels } from "../../api/modelHooks";
import type { ExportStarted, ExportStatus } from "../../api/types";
import { Button } from "../../components/ui";

export function ExportOnnxButton({ modelId, compact }: { modelId: string; compact?: boolean }) {
  const refresh = useRefreshModels();
  const start = useMutation({ mutationFn: () => api.post<ExportStarted>(`/models/${modelId}/export-onnx`, { json: {} }) });
  const id = start.data?.export_id;
  const status = useQuery({
    queryKey: ["export", id],
    queryFn: () => api.get<ExportStatus>(`/models/exports/${id}`),
    enabled: !!id,
    refetchInterval: (query) => (query.state.data && query.state.data.status !== "running" ? false : 1000),
  });
  const state = status.data?.status;
  useEffect(() => {
    if (state === "completed") refresh();
  }, [state]);
  const running = start.isPending || (!!id && state !== "completed" && state !== "failed");
  const error = start.error?.message ?? (state === "failed" ? status.data?.error : null);
  return (
    <span className="export">
      <Button size="sm" icon={<FileOutput size={14} aria-hidden />} loading={running} onClick={() => start.mutate()}>
        {compact ? "ONNX" : "Export to ONNX"}
      </Button>
      {state === "completed" && <span className="ok">Added to My models</span>}
      {error && (
        <span className="field-error" role="alert">
          {error}
        </span>
      )}
    </span>
  );
}

export const EXPORTABLE_FORMATS = ["ultralytics_pt", "hf_detector"];
