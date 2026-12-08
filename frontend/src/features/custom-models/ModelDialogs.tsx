/** Dialogs opened from the model list: test, edit spec, confirm changed files and remove. */
import { useEffect, useState } from "react";

import { useModelAdapter, useModelSpec, useRemoveModel, useSaveSpec, useVerifyModel } from "../../api/modelHooks";
import type { ModelOut } from "../../api/types";
import { Button, Dialog } from "../../components/ui";
import { SpecForm } from "./SpecForm";
import { toDraft, toPayload } from "./specDraft";
import type { SpecDraft } from "./specDraft";
import { TestPanel } from "./TestPanel";
import { TrustDialog } from "./TrustDialog";

const RUNS_CODE = ["ultralytics_pt", "rfdetr", "keras"];

interface Props {
  model: ModelOut;
  onClose: () => void;
}

export function TestDialog({ model, onClose }: Props) {
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()} title={`Test ${model.name}`}>
      <TestPanel modelId={model.id} />
    </Dialog>
  );
}

export function EditSpecDialog({ model, onClose }: Props) {
  const spec = useModelSpec(model.id);
  const save = useSaveSpec();
  const [draft, setDraft] = useState<SpecDraft | null>(null);
  useEffect(() => {
    if (spec.data && !draft) setDraft(toDraft(spec.data.spec));
  }, [spec.data, draft]);
  return (
    <Dialog
      open
      onOpenChange={(open) => !open && onClose()}
      title={`Edit ${model.name}`}
      footer={
        <>
          <Button onClick={onClose}>Cancel</Button>
          <Button
            variant="primary"
            disabled={!draft}
            loading={save.isPending}
            onClick={() => draft && save.mutate({ modelId: model.id, spec: toPayload(draft) }, { onSuccess: onClose })}
          >
            Save changes
          </Button>
        </>
      }
    >
      {draft ? <SpecForm draft={draft} onChange={setDraft} /> : <p className="muted">Loading...</p>}
      {[spec.error, save.error].map(
        (error, index) =>
          error && (
            <p key={index} className="field-error" role="alert">
              {error.message}
            </p>
          ),
      )}
    </Dialog>
  );
}

/** Pin the new hashes of files that changed on disk, after the same opt-ins as when the model was added. */
export function ConfirmChangesDialog({ model, onClose }: Props) {
  const verify = useVerifyModel();
  const adapter = useModelAdapter(model.has_adapter ? model.id : null);
  const [trustCode, setTrustCode] = useState(false);
  const accept = (adapterTrust?: { sha256: string; confirmed: boolean }) =>
    verify.mutate({ modelId: model.id, accept_changes: true, trust_code: trustCode, adapter_trust: adapterTrust }, { onSuccess: onClose });

  if (model.has_adapter) {
    return <TrustDialog open adapter={adapter.data} busy={verify.isPending} error={verify.error?.message} onCancel={onClose} onTrust={accept} />;
  }
  const runsCode = RUNS_CODE.includes(model.format ?? "");
  return (
    <Dialog
      open
      onOpenChange={(open) => !open && onClose()}
      title="The model files changed"
      footer={
        <>
          <Button onClick={onClose}>Cancel</Button>
          <Button variant="primary" disabled={runsCode && !trustCode} loading={verify.isPending} onClick={() => accept()}>
            Use the new files
          </Button>
        </>
      }
    >
      <div className="stack">
        <p>{model.state_reason}</p>
        <p className="muted small">Only continue if you changed the file yourself, for example by exporting the model again.</p>
        {runsCode && (
          <label className="check">
            <input type="checkbox" checked={trustCode} onChange={(e) => setTrustCode(e.target.checked)} />
            Loading this file can run code stored inside it. I trust where it came from.
          </label>
        )}
        {verify.error && (
          <p className="field-error" role="alert">
            {verify.error.message}
          </p>
        )}
      </div>
    </Dialog>
  );
}

export function RemoveModelDialog({ model, onClose }: Props) {
  const remove = useRemoveModel();
  return (
    <Dialog
      open
      onOpenChange={(open) => !open && onClose()}
      title={`Remove ${model.name}?`}
      footer={
        <>
          <Button onClick={onClose}>Cancel</Button>
          <Button variant="danger" loading={remove.isPending} onClick={() => remove.mutate(model.id, { onSuccess: onClose })}>
            Remove
          </Button>
        </>
      }
    >
      <p>
        {model.storage === "link"
          ? "The app forgets this model. Your original file stays where it is."
          : "The app deletes its copy of this model. Your original file is not touched."}
      </p>
      {remove.error && (
        <p className="field-error" role="alert">
          {remove.error.message}
        </p>
      )}
    </Dialog>
  );
}
