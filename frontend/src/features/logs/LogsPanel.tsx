/** Logs: search box (top right), tag chips with counts, level filter, virtualised list, TXT downloads. */
import { Download, Search } from "lucide-react";
import { useMemo, useState } from "react";

import { useJobLogs, useLogFiles, useLogTags } from "../../api/hooks";
import { absoluteUrl } from "../../api/client";
import type { LogRecord } from "../../api/types";
import { Button, Card, EmptyState, Select } from "../../components/ui";
import { formatTime } from "../../lib/format";
import { formatLogQuery, LEVELS, parseLogQuery, toggleTag } from "../../lib/logQuery";
import { VirtualList } from "./VirtualList";

const ROW_H = 26;
const VIEW_H = 420;
const PAGE_SIZE = 500;

export interface LogsPanelProps {
  jobId: string | null;
  query: string;
  onQueryChange: (query: string) => void;
  live: boolean;
}

function Row({ record }: { record: LogRecord }) {
  return (
    <div className={`log-line level-${record.level}`} title={record.message}>
      <time>{formatTime(record.ts)}</time>
      <span className="log-level">{record.level}</span>
      <span className="log-tag">{record.tag}</span>
      {record.image && <span className="log-image">{record.image}</span>}
      <span className="log-msg">{record.message}</span>
    </div>
  );
}

export function LogsPanel({ jobId, query, onQueryChange, live }: LogsPanelProps) {
  const [page, setPage] = useState(1);
  const filter = useMemo(() => parseLogQuery(query), [query]);
  const logs = useJobLogs(
    jobId,
    { tags: filter.tags, level: filter.level, q: filter.text, image: filter.image, stage: filter.stage, page, pageSize: PAGE_SIZE },
    live,
  );
  const tags = useLogTags(jobId, live);
  const files = useLogFiles(jobId, live);

  const change = (next: string) => {
    setPage(1);
    onQueryChange(next);
  };

  if (!jobId) {
    return (
      <Card title="Logs">
        <EmptyState title="No job selected">Run a job to see its logs.</EmptyState>
      </Card>
    );
  }
  const data = logs.data;
  return (
    <Card
      title="Logs"
      aria-label="Logs"
      action={
        <div className="search">
          <Search size={16} aria-hidden />
          <input
            type="search"
            aria-label="Search logs"
            placeholder="#tag level:warning text"
            value={query}
            onChange={(e) => change(e.target.value)}
          />
        </div>
      }
    >
      <div className="chips" role="group" aria-label="Tags">
        {tags.data?.tags.map((tag) => {
          const active = filter.tags.includes(tag.tag.toLowerCase());
          return (
            <button
              key={tag.tag}
              type="button"
              className={`chip ${active ? "is-active" : ""}`}
              aria-pressed={active}
              onClick={() => change(toggleTag(query, tag.tag))}
            >
              {tag.tag}
              <span className="chip-count">{tag.count}</span>
              {!!tag.errors && <span className="chip-flag chip-error">{tag.errors} errors</span>}
              {!tag.errors && !!tag.warnings && <span className="chip-flag chip-warn">{tag.warnings} warnings</span>}
            </button>
          );
        })}
      </div>
      <div className="log-tools">
        <label className="inline">
          <span className="field-label">Minimum level</span>
          <Select
            aria-label="Minimum level"
            value={filter.level ?? "all"}
            onValueChange={(level) => change(formatLogQuery({ ...filter, level: level === "all" ? undefined : level }))}
            options={[{ value: "all", label: "All" }, ...LEVELS.map((l) => ({ value: l, label: l }))]}
          />
        </label>
        <span className="muted small" aria-live="polite">
          {data ? `${data.total} lines` : ""}
        </span>
      </div>
      {data && data.items.length === 0 ? (
        <EmptyState title="No lines match">Change the search or clear the tags.</EmptyState>
      ) : (
        <VirtualList items={data?.items ?? []} rowHeight={ROW_H} height={VIEW_H} label="Log lines" render={(record) => <Row record={record} />} />
      )}
      {data && data.total_pages > 1 && (
        <div className="pager">
          <Button size="sm" disabled={page <= 1} onClick={() => setPage(page - 1)}>
            Previous
          </Button>
          <span className="muted small">
            Page {page} of {data.total_pages}
          </span>
          <Button size="sm" disabled={page >= data.total_pages} onClick={() => setPage(page + 1)}>
            Next
          </Button>
        </div>
      )}
      <div className="downloads" aria-label="Log downloads">
        {files.data?.files.map((file) => (
          <a key={file.name} className="btn btn-secondary btn-sm" href={absoluteUrl(file.url)} download>
            <Download size={14} aria-hidden /> {file.name}
          </a>
        ))}
        {files.data && files.data.files.length > 0 && (
          <a className="btn btn-secondary btn-sm" href={absoluteUrl(`/api/v1/jobs/${jobId}/logs/archive`)} download>
            <Download size={14} aria-hidden /> All logs (ZIP)
          </a>
        )}
      </div>
    </Card>
  );
}
