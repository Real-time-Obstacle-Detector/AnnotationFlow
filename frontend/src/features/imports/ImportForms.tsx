/** The five ways to add images: upload, local folder, archive, Google Drive link and video. */
import { Cloud, FileArchive, Film, FolderOpen, Upload } from "lucide-react";
import { useRef, useState } from "react";
import type { ReactNode } from "react";

import {
  useArchiveImport,
  useFolderImport,
  useGdriveImport,
  useUploadImport,
  useVideoImport,
} from "../../api/hooks";
import type { ImportAccepted } from "../../api/types";
import { GoogleDriveLogo } from "../../assets/logos";
import { Button, Field, Switch, Tabs } from "../../components/ui";

interface FormProps {
  onAccepted: (accepted: ImportAccepted) => void;
}

function ErrorLine({ error }: { error: Error | null }) {
  return error ? (
    <p className="field-error" role="alert">
      {error.message}
    </p>
  ) : null;
}

function FilePicker({ label, accept, multiple, files, onFiles, directory }: {
  label: string;
  accept?: string;
  multiple?: boolean;
  files: File[];
  onFiles: (files: File[]) => void;
  directory?: boolean;
}) {
  const input = useRef<HTMLInputElement>(null);
  const extra = directory ? ({ webkitdirectory: "" } as Record<string, string>) : {};
  return (
    <Field label={label}>
      {(props) => (
        <div className="file-picker">
          <input
            {...props}
            {...extra}
            ref={input}
            type="file"
            accept={accept}
            multiple={multiple}
            onChange={(e) => onFiles(Array.from(e.target.files ?? []))}
          />
          {files.length > 0 && (
            <span className="muted small">
              {files.length === 1 ? files[0]?.name : `${files.length} files selected`}
            </span>
          )}
        </div>
      )}
    </Field>
  );
}

function NameField({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  return (
    <Field label="Name (optional)">
      {(props) => <input {...props} value={value} onChange={(e) => onChange(e.target.value)} />}
    </Field>
  );
}

function UploadForm({ onAccepted }: FormProps) {
  const [files, setFiles] = useState<File[]>([]);
  const [name, setName] = useState("");
  const mutation = useUploadImport();
  return (
    <form
      className="stack"
      onSubmit={(e) => {
        e.preventDefault();
        mutation.mutate({ files, name: name || undefined }, { onSuccess: onAccepted });
      }}
    >
      <FilePicker label="Images" accept="image/*" multiple files={files} onFiles={setFiles} />
      <NameField value={name} onChange={setName} />
      <ErrorLine error={mutation.error} />
      <Button type="submit" variant="primary" icon={<Upload size={16} aria-hidden />} loading={mutation.isPending} disabled={!files.length}>
        Upload images
      </Button>
    </form>
  );
}

function FolderForm({ onAccepted }: FormProps) {
  const [path, setPath] = useState("");
  const [recursive, setRecursive] = useState(true);
  const [copy, setCopy] = useState(false);
  const [name, setName] = useState("");
  const mutation = useFolderImport();
  return (
    <form
      className="stack"
      onSubmit={(e) => {
        e.preventDefault();
        mutation.mutate(
          { path: path.trim(), recursive, mode: copy ? "copy" : "reference", name: name || undefined },
          { onSuccess: onAccepted },
        );
      }}
    >
      <Field label="Folder path on this computer" hint="For example /Users/me/photos. The server reads it directly.">
        {(props) => <input {...props} value={path} onChange={(e) => setPath(e.target.value)} placeholder="/path/to/images" />}
      </Field>
      <Switch label="Include sub-folders" checked={recursive} onCheckedChange={setRecursive} />
      <Switch label="Copy the images into AnnotationFlow" checked={copy} onCheckedChange={setCopy} />
      <NameField value={name} onChange={setName} />
      <ErrorLine error={mutation.error} />
      <Button type="submit" variant="primary" icon={<FolderOpen size={16} aria-hidden />} loading={mutation.isPending} disabled={!path.trim()}>
        Import folder
      </Button>
    </form>
  );
}

function ArchiveForm({ onAccepted }: FormProps) {
  const [files, setFiles] = useState<File[]>([]);
  const [path, setPath] = useState("");
  const [name, setName] = useState("");
  const mutation = useArchiveImport();
  const ready = files.length > 0 || path.trim() !== "";
  return (
    <form
      className="stack"
      onSubmit={(e) => {
        e.preventDefault();
        mutation.mutate({ file: files[0], path: files.length ? undefined : path.trim(), name: name || undefined }, { onSuccess: onAccepted });
      }}
    >
      <FilePicker label="ZIP or TAR file" accept=".zip,.tar,.tar.gz,.tgz,.tar.bz2,.tar.xz" files={files} onFiles={setFiles} />
      <Field label="Or a path on this computer">
        {(props) => <input {...props} value={path} onChange={(e) => setPath(e.target.value)} disabled={files.length > 0} />}
      </Field>
      <NameField value={name} onChange={setName} />
      <ErrorLine error={mutation.error} />
      <Button type="submit" variant="primary" icon={<FileArchive size={16} aria-hidden />} loading={mutation.isPending} disabled={!ready}>
        Import archive
      </Button>
    </form>
  );
}

function DriveForm({ onAccepted }: FormProps) {
  const [url, setUrl] = useState("");
  const [name, setName] = useState("");
  const mutation = useGdriveImport();
  return (
    <form
      className="stack"
      onSubmit={(e) => {
        e.preventDefault();
        mutation.mutate({ url: url.trim(), name: name || undefined }, { onSuccess: onAccepted });
      }}
    >
      <Field label="Google Drive link" hint="The file or folder must be shared as Anyone with the link.">
        {(props) => <input {...props} type="url" value={url} onChange={(e) => setUrl(e.target.value)} placeholder="https://drive.google.com/..." />}
      </Field>
      <NameField value={name} onChange={setName} />
      <ErrorLine error={mutation.error} />
      <Button type="submit" variant="primary" icon={<Cloud size={16} aria-hidden />} loading={mutation.isPending} disabled={!url.trim()}>
        Import from Drive
      </Button>
    </form>
  );
}

function VideoForm({ onAccepted }: FormProps) {
  const [files, setFiles] = useState<File[]>([]);
  const [path, setPath] = useState("");
  const [mode, setMode] = useState<"every_n" | "fps">("every_n");
  const [amount, setAmount] = useState("10");
  const [maxFrames, setMaxFrames] = useState("");
  const [name, setName] = useState("");
  const mutation = useVideoImport();
  const ready = files.length > 0 || path.trim() !== "";
  return (
    <form
      className="stack"
      onSubmit={(e) => {
        e.preventDefault();
        const value = Number(amount);
        mutation.mutate(
          {
            file: files[0],
            path: files.length ? undefined : path.trim(),
            ...(mode === "every_n" ? { every_n: Math.max(1, Math.round(value)) } : { frames_per_second: value }),
            max_frames: maxFrames ? Number(maxFrames) : undefined,
            name: name || undefined,
          },
          { onSuccess: onAccepted },
        );
      }}
    >
      <FilePicker label="Video file" accept="video/*" files={files} onFiles={setFiles} />
      <Field label="Or a path on this computer">
        {(props) => <input {...props} value={path} onChange={(e) => setPath(e.target.value)} disabled={files.length > 0} />}
      </Field>
      <div className="row">
        <Field label="Take a frame">
          {(props) => (
            <select {...props} value={mode} onChange={(e) => setMode(e.target.value as "every_n" | "fps")}>
              <option value="every_n">every N frames</option>
              <option value="fps">N frames per second</option>
            </select>
          )}
        </Field>
        <Field label="N">{(props) => <input {...props} type="number" min="0.1" step="any" value={amount} onChange={(e) => setAmount(e.target.value)} />}</Field>
        <Field label="Max frames">
          {(props) => <input {...props} type="number" min="1" value={maxFrames} onChange={(e) => setMaxFrames(e.target.value)} />}
        </Field>
      </div>
      <NameField value={name} onChange={setName} />
      <ErrorLine error={mutation.error} />
      <Button type="submit" variant="primary" icon={<Film size={16} aria-hidden />} loading={mutation.isPending} disabled={!ready}>
        Extract frames
      </Button>
    </form>
  );
}

export function ImportForms({ onAccepted }: FormProps): ReactNode {
  const [tab, setTab] = useState("upload");
  return (
    <Tabs
      value={tab}
      onValueChange={setTab}
      items={[
        { value: "upload", label: "Upload", icon: <Upload size={16} aria-hidden />, content: <UploadForm onAccepted={onAccepted} /> },
        { value: "folder", label: "Folder", icon: <FolderOpen size={16} aria-hidden />, content: <FolderForm onAccepted={onAccepted} /> },
        { value: "archive", label: "Archive", icon: <FileArchive size={16} aria-hidden />, content: <ArchiveForm onAccepted={onAccepted} /> },
        { value: "gdrive", label: "Google Drive", icon: <GoogleDriveLogo height={16} />, content: <DriveForm onAccepted={onAccepted} /> },
        { value: "video", label: "Video", icon: <Film size={16} aria-hidden />, content: <VideoForm onAccepted={onAccepted} /> },
      ]}
    />
  );
}
