/** Step 2 of the wizard: type a path, browse folders through the backend, or drop a file (which is copied). */
import { ArrowUp, File as FileIcon, Folder } from "lucide-react";
import { useState } from "react";

import { useFsList, useUploadModel } from "../../api/modelHooks";
import { Button, Field, IconButton } from "../../components/ui";
import { formatBytes } from "../../lib/format";

interface Props {
  label: string;
  value: string;
  onChange: (path: string, uploaded: boolean) => void;
}

export function FileStep({ label, value, onChange }: Props) {
  const [browsing, setBrowsing] = useState(false);
  const [folder, setFolder] = useState<string | null>(null);
  const listing = useFsList(folder, browsing);
  const upload = useUploadModel();
  const send = (file: File | undefined) => {
    if (file) upload.mutate(file, { onSuccess: (done) => onChange(done.path, true) });
  };
  const data = listing.data;
  const join = (name: string) => `${data?.path.replace(/[\\/]$/, "")}/${name}`;

  return (
    <div
      className="stack drop-zone"
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault();
        send(e.dataTransfer.files[0]);
      }}
    >
      <Field label={label} hint="Type a path on this computer, browse, or drop a file here. Dropped files are copied into the app.">
        {(props) => <input {...props} value={value} onChange={(e) => onChange(e.target.value, false)} />}
      </Field>
      <div className="inline">
        <Button size="sm" onClick={() => setBrowsing((v) => !v)} aria-expanded={browsing}>
          {browsing ? "Hide browser" : "Browse"}
        </Button>
        <input type="file" aria-label={`Upload ${label.toLowerCase()}`} onChange={(e) => send(e.target.files?.[0])} />
        {upload.isPending && <span className="muted small">Copying the file...</span>}
      </div>
      {upload.error && (
        <p className="field-error" role="alert">
          {upload.error.message}
        </p>
      )}
      {browsing && (
        <div className="browser">
          <div className="inline">
            <IconButton label="Parent folder" disabled={!data?.parent} onClick={() => setFolder(data?.parent ?? null)}>
              <ArrowUp size={14} aria-hidden />
            </IconButton>
            <code className="small">{data?.path}</code>
          </div>
          {listing.error && (
            <p className="field-error" role="alert">
              {listing.error.message}
            </p>
          )}
          <ul>
            {data?.entries.map((entry) => (
              <li key={entry.name}>
                <button
                  type="button"
                  className="browser-entry"
                  onClick={() => (entry.kind === "dir" ? setFolder(join(entry.name)) : onChange(join(entry.name), false))}
                >
                  {entry.kind === "dir" ? <Folder size={14} aria-hidden /> : <FileIcon size={14} aria-hidden />}
                  <span>{entry.name}</span>
                  {entry.size != null && <span className="muted">{formatBytes(entry.size)}</span>}
                </button>
                {entry.kind === "dir" && entry.looks_like && (
                  <Button size="sm" onClick={() => onChange(join(entry.name), false)}>
                    Use folder
                  </Button>
                )}
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
