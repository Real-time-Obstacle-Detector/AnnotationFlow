/** Import tab: add images, see every import with its report, and pick the one the job will use. */
import { CircleCheck, Eye, ImageOff, Trash2, TriangleAlert } from "lucide-react";
import { useState } from "react";

import { useDeleteImport, useImportFiles, useImports } from "../../api/hooks";
import { absoluteUrl } from "../../api/client";
import { useEventStream } from "../../api/sse";
import type { ImportOut } from "../../api/types";
import { Badge, Button, Card, Dialog, EmptyState, IconButton, Progress } from "../../components/ui";
import type { Tone } from "../../components/ui";
import { formatBytes, titleCase } from "../../lib/format";
import { useWorkspace } from "../shell/workspace";
import { ImportForms } from "./ImportForms";

const TONE: Record<string, Tone> = { queued: "neutral", running: "accent", ready: "success", failed: "error" };

export function ImportsPanel() {
  const { settings, update, setTab } = useWorkspace();
  const imports = useImports();
  const [viewing, setViewing] = useState<string | null>(null);
  const items = imports.data?.items ?? [];

  return (
    <div className="two-col">
      <Card title="Add images">
        <ImportForms onAccepted={(accepted) => update({ importId: accepted.import_id })} />
      </Card>
      <Card title="Imports" aria-label="Imports">
        {items.length === 0 ? (
          <EmptyState icon={<ImageOff size={28} aria-hidden />} title="No images yet">
            Upload files, point to a folder, or paste a Drive link to begin.
          </EmptyState>
        ) : (
          <ul className="import-list">
            {items.map((item) => (
              <ImportRow
                key={item.id}
                item={item}
                selected={settings.importId === item.id}
                onSelect={() => {
                  update({ importId: item.id });
                  setTab("run");
                }}
                onView={() => setViewing(item.id)}
              />
            ))}
          </ul>
        )}
      </Card>
      {viewing && <ImportReportDialog item={items.find((i) => i.id === viewing)} onClose={() => setViewing(null)} />}
    </div>
  );
}

function ImportLive({ id }: { id: string }) {
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null);
  useEventStream({
    path: `/imports/${id}/events`,
    types: ["progress"],
    onEvent: (event) => {
      const data = event.data as { done?: number; total?: number };
      if (typeof data.done === "number" && typeof data.total === "number") setProgress({ done: data.done, total: data.total });
    },
  });
  if (!progress) return null;
  return (
    <div className="import-progress">
      <Progress value={progress.done} max={progress.total} label="Import progress" />
      <span className="muted small">
        {progress.done} of {progress.total}
      </span>
    </div>
  );
}

function ImportRow({ item, selected, onSelect, onView }: { item: ImportOut; selected: boolean; onSelect: () => void; onView: () => void }) {
  const remove = useDeleteImport();
  const active = item.status === "queued" || item.status === "running";
  return (
    <li className={`import-row ${selected ? "is-selected" : ""}`}>
      <div className="import-main">
        <div className="import-title">
          <strong>{item.name}</strong>
          <Badge tone={TONE[item.status] ?? "neutral"}>{titleCase(item.status)}</Badge>
          {selected && <Badge tone="accent">Job source</Badge>}
        </div>
        <p className="muted small">
          {titleCase(item.kind)} · {item.file_count} images · {formatBytes(item.bytes)}
        </p>
        {item.status === "failed" && item.error && (
          <p className="field-error" role="alert">
            <TriangleAlert size={14} aria-hidden /> {item.error.message}
          </p>
        )}
        {active && <ImportLive id={item.id} />}
      </div>
      <div className="import-actions">
        <Button size="sm" variant={selected ? "secondary" : "primary"} icon={<CircleCheck size={14} aria-hidden />} disabled={item.status !== "ready"} onClick={onSelect}>
          Use
        </Button>
        <IconButton label={`View ${item.name}`} onClick={onView} disabled={item.status !== "ready"}>
          <Eye size={16} aria-hidden />
        </IconButton>
        <IconButton label={`Delete ${item.name}`} onClick={() => remove.mutate(item.id)} disabled={active}>
          <Trash2 size={16} aria-hidden />
        </IconButton>
      </div>
      {remove.error && (
        <p className="field-error" role="alert">
          {remove.error.message}
        </p>
      )}
    </li>
  );
}

function ImportReportDialog({ item, onClose }: { item?: ImportOut; onClose: () => void }) {
  const [page, setPage] = useState(1);
  const files = useImportFiles(item?.id ?? null, page);
  if (!item) return null;
  const report = item.report;
  const skipped = Object.entries(report?.skipped ?? {}).filter(([, count]) => count > 0);
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()} title={item.name} description={`${item.file_count} images imported`}>
      <dl className="report">
        <div>
          <dt>Images</dt>
          <dd>{report?.files ?? item.file_count}</dd>
        </div>
        <div>
          <dt>Duplicates</dt>
          <dd>{report?.duplicates_in_import ?? 0}</dd>
        </div>
        <div>
          <dt>Video groups</dt>
          <dd>{report?.groups ?? 0}</dd>
        </div>
        <div>
          <dt>Size</dt>
          <dd>{formatBytes(item.bytes)}</dd>
        </div>
      </dl>
      {skipped.length > 0 && (
        <p className="muted small">
          Skipped: {skipped.map(([reason, count]) => `${count} ${reason.replace(/_/g, " ")}`).join(", ")}
        </p>
      )}
      <div className="thumbs">
        {files.data?.items.map((file) => (
          <figure key={file.file_id}>
            <img src={absoluteUrl(file.thumb_url)} alt={file.name} loading="lazy" width={96} height={96} />
            <figcaption title={file.name}>{file.name}</figcaption>
          </figure>
        ))}
      </div>
      {files.data && files.data.total_pages > 1 && (
        <div className="pager">
          <Button size="sm" disabled={page <= 1} onClick={() => setPage(page - 1)}>
            Previous
          </Button>
          <span className="muted small">
            Page {page} of {files.data.total_pages}
          </span>
          <Button size="sm" disabled={page >= files.data.total_pages} onClick={() => setPage(page + 1)}>
            Next
          </Button>
        </div>
      )}
    </Dialog>
  );
}
