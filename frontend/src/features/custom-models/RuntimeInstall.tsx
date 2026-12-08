/** Runtime env status, the install confirmation dialog (D25) and its live progress. */
import { Download } from "lucide-react";
import { useState } from "react";

import { useInstallRuntime, useRefreshModels, useRuntimes } from "../../api/modelHooks";
import { useEventStream } from "../../api/sse";
import { Badge, Button, Dialog, Progress } from "../../components/ui";
import type { Tone } from "../../components/ui";

const TONE: Record<string, Tone> = { ready: "success", missing: "neutral", installing: "accent", broken: "error" };
const LABEL: Record<string, string> = { ready: "Ready", missing: "Not installed", installing: "Installing", broken: "Broken" };
const INSTALL_EVENTS = ["job_status", "stage_started", "progress", "log"] as const;

export function RuntimeBadge({ status }: { status: string }) {
  return <Badge tone={TONE[status] ?? "neutral"}>{LABEL[status] ?? status}</Badge>;
}

interface Live {
  title: string;
  done: number;
  total: number;
  lines: string[];
  result: "completed" | "failed" | null;
  error: string | null;
}

const IDLE: Live = { title: "Starting", done: 0, total: 5, lines: [], result: null, error: null };

function InstallBody({ name, onClose }: { name: string; onClose: () => void }) {
  const runtimes = useRuntimes();
  const runtime = runtimes.data?.items.find((r) => r.name === name);
  const install = useInstallRuntime();
  const refresh = useRefreshModels();
  const [live, setLive] = useState<Live>(IDLE);
  const installId = install.data?.job_id ?? runtime?.install_id ?? null;

  useEventStream({
    path: installId ? `/runtimes/installs/${installId}/events` : null,
    types: INSTALL_EVENTS,
    onEvent: ({ type, data }) => {
      const payload = data as Record<string, unknown>;
      setLive((state) => {
        if (type === "stage_started") return { ...state, title: String(payload.title) };
        if (type === "progress") return { ...state, done: Number(payload.done), total: Number(payload.total) };
        if (type === "log") return { ...state, lines: [...state.lines, String(payload.message)].slice(-8) };
        if (payload.status === "completed" || payload.status === "failed") {
          return { ...state, result: payload.status, error: (payload.error as string | undefined) ?? null };
        }
        return state;
      });
      if (type === "job_status") refresh();
    },
  });

  const started = !!installId || install.isPending;
  return (
    <div className="stack">
      {!started && (
        <>
          <p>
            <strong>{runtime?.title ?? name}</strong> is a separate Python environment for this kind of model. Installing it
            downloads packages from the internet with uv
            {runtime?.install_size_estimate_mb ? ` (about ${runtime.install_size_estimate_mb} MB, more with NVIDIA CUDA)` : ""}.
            Your images and models are not sent anywhere.
          </p>
          {runtime?.error && <p className="warn">{runtime.error}</p>}
        </>
      )}
      {install.error && (
        <p className="field-error" role="alert">
          {install.error.message}
        </p>
      )}
      {started && (
        <>
          <p aria-live="polite">
            {live.result === "completed" ? `${name} is ready.` : live.result === "failed" ? `Install failed: ${live.error ?? "see the log"}` : live.title}
          </p>
          <Progress value={live.result === "completed" ? live.total : live.done} max={live.total} label="Install progress" />
          <pre className="code-block" aria-label="Install log">
            {live.lines.join("\n")}
          </pre>
        </>
      )}
      <footer className="dialog-foot">
        <Button onClick={onClose}>{started ? "Close" : "Cancel"}</Button>
        {(!started || live.result === "failed") && (
          <Button
            variant="primary"
            icon={<Download size={16} aria-hidden />}
            onClick={() => {
              setLive(IDLE);
              install.mutate(name);
            }}
          >
            Install {name}
          </Button>
        )}
      </footer>
    </div>
  );
}

export function RuntimeInstallDialog({ name, onClose }: { name: string | null; onClose: () => void }) {
  return (
    <Dialog open={!!name} onOpenChange={(open) => !open && onClose()} title="Install runtime">
      {name && <InstallBody key={name} name={name} onClose={onClose} />}
    </Dialog>
  );
}

/** One line telling whether a model's env is installed, with the button that opens the confirmation. */
export function RuntimeNotice({ runtime }: { runtime: string | null | undefined }) {
  const runtimes = useRuntimes();
  const [open, setOpen] = useState(false);
  const info = runtimes.data?.items.find((r) => r.name === runtime);
  if (!info) return null;
  return (
    <div className="inline">
      <span className="small">Runtime {info.name}</span>
      <RuntimeBadge status={info.status} />
      {info.status !== "ready" && (
        <Button size="sm" icon={<Download size={14} aria-hidden />} onClick={() => setOpen(true)}>
          {info.status === "installing" ? "Show progress" : "Install"}
        </Button>
      )}
      <RuntimeInstallDialog name={open ? info.name : null} onClose={() => setOpen(false)} />
    </div>
  );
}
