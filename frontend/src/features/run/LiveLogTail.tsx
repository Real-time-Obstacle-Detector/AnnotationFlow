/** Last log lines of the running job, newest at the bottom; pauses auto-scroll when the user scrolls up. */
import { useEffect, useRef } from "react";

import type { LogRecord } from "../../api/types";
import { formatTime } from "../../lib/format";

export function LogLine({ record }: { record: LogRecord }) {
  return (
    <li className={`log-line level-${record.level}`}>
      <time>{formatTime(record.ts)}</time>
      <span className="log-tag">{record.tag}</span>
      {record.image && <span className="log-image">{record.image}</span>}
      <span className="log-msg">{record.message}</span>
    </li>
  );
}

export function LiveLogTail({ logs, dropped }: { logs: LogRecord[]; dropped: number }) {
  const box = useRef<HTMLDivElement>(null);
  const stick = useRef(true);
  useEffect(() => {
    const el = box.current;
    if (el && stick.current) el.scrollTop = el.scrollHeight;
  }, [logs]);
  return (
    <div
      ref={box}
      className="log-tail"
      role="log"
      aria-label="Live log"
      tabIndex={0}
      onScroll={(e) => {
        const el = e.currentTarget;
        stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24;
      }}
    >
      {logs.length === 0 ? (
        <p className="muted small">Waiting for log lines.</p>
      ) : (
        <ul>
          {logs.map((record) => (
            <LogLine key={`${record.job_id}-${record.seq}`} record={record} />
          ))}
        </ul>
      )}
      {dropped > 0 && <p className="muted small">{dropped} lines were not shown live; the Logs tab has all of them.</p>}
    </div>
  );
}
