/** Try a registered model on one image: pick it, run, see the overlay, the detections, timing and device. */
import { ScanSearch } from "lucide-react";
import { useState } from "react";

import { absoluteUrl } from "../../api/client";
import { useImportFiles } from "../../api/hooks";
import { useModels, useTestModel } from "../../api/modelHooks";
import { Button, Field, Select, Slider } from "../../components/ui";
import { useWorkspace } from "../shell/workspace";
import { RuntimeNotice } from "./RuntimeInstall";

export function TestPanel({ modelId }: { modelId: string }) {
  const { settings } = useWorkspace();
  const models = useModels();
  const model = models.data?.items.find((m) => m.id === modelId);
  const files = useImportFiles(settings.importId, 1);
  const test = useTestModel(modelId);
  const [fileId, setFileId] = useState("");
  const [upload, setUpload] = useState<File | null>(null);
  const [conf, setConf] = useState(0.25);
  const items = files.data?.items ?? [];
  const chosen = fileId || items[0]?.file_id || "";
  const image = settings.importId && chosen ? { import_id: settings.importId, file_id: chosen } : undefined;
  const ready = model?.state === "ready" && model.runtime_status === "ready";
  const result = test.data;

  return (
    <div className="stack">
      <RuntimeNotice runtime={model?.runtime} />
      {items.length > 0 && (
        <Field label="Image from the current import">
          {(props) => (
            <Select
              {...props}
              value={chosen}
              onValueChange={(value) => {
                setFileId(value);
                setUpload(null);
              }}
              options={items.map((f) => ({ value: f.file_id, label: f.name }))}
            />
          )}
        </Field>
      )}
      <Field label={items.length ? "Or another image" : "Image"}>
        {(props) => <input {...props} type="file" accept="image/*" onChange={(e) => setUpload(e.target.files?.[0] ?? null)} />}
      </Field>
      <Slider label="Test confidence" value={conf} onValueChange={setConf} format={(v) => v.toFixed(2)} />
      <div className="inline">
        <Button
          variant="primary"
          icon={<ScanSearch size={16} aria-hidden />}
          loading={test.isPending}
          disabled={!ready || (!upload && !image)}
          onClick={() => test.mutate(upload ? { file: upload, conf } : { image, conf })}
        >
          Run test
        </Button>
      </div>
      {test.error && (
        <p className="field-error" role="alert">
          {test.error.message}
        </p>
      )}
      {result && (
        <>
          <img className="overlay" src={absoluteUrl(result.overlay_url)} alt={`${result.detections.length} detections drawn on the image`} />
          <p className="small muted">
            {result.detections.length} detections on {result.device} · load {Math.round(result.timing_ms.load)} ms, predict{" "}
            {Math.round(result.timing_ms.predict)} ms
          </p>
          {result.detections.length > 0 && (
            <table className="plain-table">
              <thead>
                <tr>
                  <th>Class</th>
                  <th>Score</th>
                  <th>Box (x1, y1, x2, y2)</th>
                </tr>
              </thead>
              <tbody>
                {result.detections.map((d, index) => (
                  <tr key={index}>
                    <td>{d.class_name}</td>
                    <td>{d.score.toFixed(2)}</td>
                    <td>{d.box.map((v) => Math.round(v)).join(", ")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </>
      )}
    </div>
  );
}
