/** One download's progress bar with speed, time left, pause, resume and cancel. */
import { Pause, Play, X } from "lucide-react";
import { useState } from "react";

import { resumeDownload, isActive, useDownloadControl, useRefreshCatalog } from "../../api/catalogHooks";
import { ApiError } from "../../api/client";
import { useEventStream } from "../../api/sse";
import type { DownloadOut } from "../../api/types";
import { Button, Progress } from "../../components/ui";
import { formatBytes, formatSeconds } from "../../lib/format";
import { TokenDialog } from "./TokenDialog";

const ERRORS: Record<string, string> = {
  network_error: "The connection failed. Resume to continue.",
  token_required: "The token is needed again.",
  token_rejected: "The token was refused.",
  not_found: "The file is no longer at its source.",
  disk_full: "There is not enough free disk space.",
  checksum_mismatch: "The downloaded file did not match its checksum.",
  catalog_mismatch: "The file changed at its source. The app's model list needs an update.",
  download_failed: "The download failed.",
};

function Speed({ id, onChange }: { id: string; onChange: (text: string) => void }) {
  useEventStream({
    path: `/downloads/${id}/events`,
    types: ["progress"],
    onEvent: ({ data }) => {
      const p = data as { speed_bps: number; eta_s: number | null };
      if (p.speed_bps > 0) onChange(`${formatBytes(p.speed_bps)}/s${p.eta_s ? `, ${formatSeconds(p.eta_s)} left` : ""}`);
    },
  });
  return null;
}

export function DownloadProgress({ download }: { download: DownloadOut }) {
  const control = useDownloadControl();
  const refresh = useRefreshCatalog();
  const [speed, setSpeed] = useState("");
  const [provider, setProvider] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const active = isActive(download.status);
  const resumable = download.status === "paused" || download.status === "failed";
  const total = download.bytes_total ?? 0;

  const resume = async (token?: string) => {
    setError(null);
    try {
      await resumeDownload(download.id, token);
      setProvider(null);
      refresh();
    } catch (failure) {
      if (failure instanceof ApiError && failure.code === "token_required") {
        setProvider((failure.details as { provider?: string } | undefined)?.provider ?? "huggingface");
      } else setError(failure instanceof Error ? failure.message : "Could not resume.");
    }
  };

  return (
    <div className="download">
      {download.status === "running" && <Speed id={download.id} onChange={setSpeed} />}
      <Progress value={download.bytes_done} max={total || 1} label={`Download of ${download.name}`} />
      <div className="download-line">
        <span className="small muted download-text" aria-live="polite">
          {download.status} · {formatBytes(download.bytes_done)} of {formatBytes(total)}
          {download.status === "running" && speed ? ` · ${speed}` : ""}
        </span>
        <span className="inline">
          {active && (
            <Button size="sm" icon={<Pause size={14} aria-hidden />} onClick={() => control.mutate({ id: download.id, action: "pause" })}>
              Pause
            </Button>
          )}
          {resumable && (
            <Button size="sm" icon={<Play size={14} aria-hidden />} onClick={() => void resume()}>
              Resume
            </Button>
          )}
          {(active || resumable) && (
            <Button size="sm" icon={<X size={14} aria-hidden />} onClick={() => control.mutate({ id: download.id, action: "cancel" })}>
              Cancel
            </Button>
          )}
        </span>
      </div>
      {download.error_code && <p className="warn">{ERRORS[download.error_code] ?? download.error_code}</p>}
      {(error || control.error) && (
        <p className="field-error" role="alert">
          {error ?? control.error?.message}
        </p>
      )}
      <TokenDialog provider={provider} onCancel={() => setProvider(null)} onSubmit={(token) => void resume(token)} />
    </div>
  );
}
