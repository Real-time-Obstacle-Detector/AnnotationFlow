/** The model card: licence, objects, resources, accuracy, files and the download or use action. */
import { Download, Trash2 } from "lucide-react";
import { useState } from "react";

import { useDeleteDownloaded, useDownloads, useModelCard, isActive } from "../../api/catalogHooks";
import { Button, Dialog } from "../../components/ui";
import { formatBytes } from "../../lib/format";
import { RuntimeNotice } from "../custom-models/RuntimeInstall";
import { useWorkspace } from "../shell/workspace";
import { DownloadConfirmDialog } from "./DownloadConfirmDialog";
import { DownloadProgress } from "./DownloadProgress";
import { ObjectPickerDialog } from "./ObjectPickerDialog";
import { BrandLogo, LicenseBadge, PLATFORM_LABEL } from "./shared";

const percent = (value: number | null | undefined) => (value == null ? "-" : value.toFixed(3));

export function ModelCardDialog({ id, onClose, onUsed }: { id: string; onClose: () => void; onUsed: () => void }) {
  const card = useModelCard(id);
  const downloads = useDownloads();
  const remove = useDeleteDownloaded();
  const { settings, update } = useWorkspace();
  const [step, setStep] = useState<"card" | "download" | "pick" | "delete">("card");
  const data = card.data;
  const download = downloads.data?.items.find((d) => d.catalog_id === id && d.status !== "completed" && d.status !== "cancelled");

  if (!data) {
    return (
      <Dialog open onOpenChange={(open) => !open && onClose()} title="Model">
        <p className={card.error ? "field-error" : "muted"}>{card.error?.message ?? "Loading..."}</p>
      </Dialog>
    );
  }
  if (step === "download") return <DownloadConfirmDialog card={data} onClose={() => setStep("card")} />;
  if (step === "pick") {
    const same = settings.detector.catalogId === data.id;
    return (
      <ObjectPickerDialog
        title={`Objects of ${data.name}`}
        names={data.classes}
        initial={{
          classes: same ? settings.detector.classes : [],
          conf: settings.confidence,
          iou: settings.detector.iou,
          perClassConf: same ? settings.detector.perClassConf : {},
        }}
        onCancel={() => setStep("card")}
        onApply={({ classes, conf, iou, perClassConf }) => {
          update({
            confidence: conf,
            detector: { ...settings.detector, source: "catalog", catalogId: data.id, classes, iou, perClassConf },
          });
          onUsed();
        }}
      />
    );
  }

  const { resources } = data;
  const onDisk = data.state !== "not_downloaded" && !!data.model_id;
  return (
    <Dialog
      open
      onOpenChange={(open) => !open && onClose()}
      title={data.name}
      footer={
        <>
          {onDisk && !isActive(download?.status) && (
            <Button
              variant={step === "delete" ? "danger" : "secondary"}
              icon={<Trash2 size={14} aria-hidden />}
              loading={remove.isPending}
              onClick={() => (step === "delete" ? remove.mutate(data.model_id!, { onSuccess: () => setStep("card") }) : setStep("delete"))}
            >
              {step === "delete" ? "Confirm delete" : "Delete from cache"}
            </Button>
          )}
          {data.state === "ready" ? (
            <Button variant="primary" onClick={() => setStep("pick")}>
              Use this model
            </Button>
          ) : (
            !isActive(download?.status) && (
              <Button variant="primary" icon={<Download size={16} aria-hidden />} onClick={() => setStep("download")}>
                {data.state === "partial" ? "Resume" : "Download"}
              </Button>
            )
          )}
        </>
      }
    >
      <div className="stack">
        <p className="inline">
          <BrandLogo id={data.publisher.logo} height={24} />
          <strong>{data.publisher.name}</strong>
          <LicenseBadge license={data.license} />
        </p>
        <p>{data.summary}</p>
        <a href={data.source_url} target="_blank" rel="noreferrer" className="small">
          Source on {PLATFORM_LABEL[data.platform] ?? data.platform}
        </a>
        {download && <DownloadProgress download={download} />}
        {data.state === "broken" && <p className="warn">A file is damaged. Download the model again.</p>}
        <RuntimeNotice runtime={data.runtime} />
        {remove.error && (
          <p className="field-error" role="alert">
            {remove.error.message}
          </p>
        )}
        <h3 className="card-title">Objects ({data.classes.length})</h3>
        <ul className="object-chips">
          {data.classes.map((name) => (
            <li key={name}>{name}</li>
          ))}
        </ul>
        <h3 className="card-title">Resources</h3>
        <ul className="plain-list">
          <li>Download size: {formatBytes(data.size_bytes)}</li>
          {resources.params_m != null && <li>Parameters: {resources.params_m} million</li>}
          {resources.est_cpu_ms != null ? (
            <li>
              {resources.est_cpu_ms} ms per image, {resources.est_ram_mb} MB memory (measured on {resources.measured_on})
            </li>
          ) : (
            <li>Speed and memory are not measured for this model yet.</li>
          )}
        </ul>
        {data.metrics.length > 0 && (
          <>
            <h3 className="card-title">Accuracy</h3>
            <table className="plain-table">
              <thead>
                <tr>
                  <th>Dataset</th>
                  <th>mAP50-95</th>
                  <th>mAP50</th>
                  <th>Precision</th>
                  <th>Recall</th>
                </tr>
              </thead>
              <tbody>
                {data.metrics.map((m) => (
                  <tr key={m.dataset}>
                    <td>
                      <a href={m.source} target="_blank" rel="noreferrer">
                        {m.dataset}
                      </a>
                    </td>
                    <td>{percent(m.map50_95)}</td>
                    <td>{percent(m.map50)}</td>
                    <td>{percent(m.precision)}</td>
                    <td>{percent(m.recall)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </>
        )}
        <h3 className="card-title">Files</h3>
        <ul className="plain-list">
          {data.files.map((file) => (
            <li key={file.path}>
              {file.path}, {formatBytes(file.size)}
            </li>
          ))}
        </ul>
      </div>
    </Dialog>
  );
}
