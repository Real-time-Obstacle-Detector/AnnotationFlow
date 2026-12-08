/** Downloads: dataset ZIP, drawn-boxes ZIP and re-export. */
import { Download, RefreshCw } from "lucide-react";

import { useOutputs, useReExport } from "../../api/hooks";
import { absoluteUrl } from "../../api/client";
import type { OutputsOut } from "../../api/types";
import { Badge, Button, Card, EmptyState } from "../../components/ui";
import { formatBytes } from "../../lib/format";
import { useWorkspace } from "../shell/workspace";

function OutputRow({ label, file }: { label: string; file: OutputsOut["dataset_zip"] }) {
  return (
    <li className="output-row">
      <span>
        {label}
        {file.ready && file.bytes ? <span className="muted"> · {formatBytes(file.bytes)}</span> : null}
      </span>
      {file.ready && file.url ? (
        <a className="btn btn-primary btn-sm" href={absoluteUrl(file.url)} download>
          <Download size={14} aria-hidden /> Download
        </a>
      ) : (
        <Badge>{file.requested ? "Not built" : "Not requested"}</Badge>
      )}
    </li>
  );
}

export function OutputsPanel({ jobId, completed }: { jobId: string | null; completed: boolean }) {
  const { settings } = useWorkspace();
  const outputs = useOutputs(jobId, completed);
  const reExport = useReExport(jobId ?? "");
  if (!jobId || !completed) {
    return (
      <Card title="Downloads">
        <EmptyState title="Not ready">The downloads appear when the job has completed.</EmptyState>
      </Card>
    );
  }
  const data = outputs.data;
  return (
    <Card
      title="Downloads"
      aria-label="Downloads"
      action={
        <Button
          size="sm"
          icon={<RefreshCw size={14} aria-hidden />}
          loading={reExport.isPending || data?.export_state === "running"}
          onClick={() => reExport.mutate({ formats: settings.formats, visualize: settings.visualize, zip: true })}
        >
          Re-export with current formats
        </Button>
      }
    >
      {outputs.error && <p className="field-error" role="alert">{outputs.error.message}</p>}
      {reExport.error && <p className="field-error" role="alert">{reExport.error.message}</p>}
      {data && (
        <>
          <p className="muted small">Formats: {(data.formats ?? []).join(", ")}</p>
          <ul className="output-list">
            <OutputRow label="Dataset ZIP" file={data.dataset_zip} />
            <OutputRow label="Images with boxes drawn (ZIP)" file={data.visualized_zip} />
          </ul>
          {data.export_state === "failed" && <p className="field-error" role="alert">{data.export_error ?? "The export failed."}</p>}
        </>
      )}
    </Card>
  );
}
