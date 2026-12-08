/** "My models" screen: registered models with their state and actions, and the runtime envs. */
import { Download, FileDown, Pencil, Plus, ScanSearch, Trash2, TriangleAlert } from "lucide-react";
import { useState } from "react";

import { absoluteUrl } from "../../api/client";
import { useModels, useRemoveRuntime, useRuntimes } from "../../api/modelHooks";
import type { ModelOut } from "../../api/types";
import { Badge, Button, Card, EmptyState, IconButton } from "../../components/ui";
import type { Tone } from "../../components/ui";
import { EXPORTABLE_FORMATS, ExportOnnxButton } from "../catalog/ExportOnnxButton";
import { useWorkspace } from "../shell/workspace";
import { AddModelWizard } from "./AddModelWizard";
import { FORMAT_LABEL, FrameworkLogo } from "./frameworks";
import { ConfirmChangesDialog, EditSpecDialog, RemoveModelDialog, TestDialog } from "./ModelDialogs";
import { RuntimeBadge, RuntimeInstallDialog, RuntimeNotice } from "./RuntimeInstall";

const STATE: Record<string, { label: string; tone: Tone }> = {
  ready: { label: "Ready", tone: "success" },
  broken: { label: "Changed on disk", tone: "error" },
  missing: { label: "Missing file", tone: "error" },
  copying: { label: "Copying", tone: "accent" },
};

type Action = { kind: "test" | "edit" | "confirm" | "remove"; model: ModelOut };

function ModelRow({ model, onAction }: { model: ModelOut; onAction: (action: Action) => void }) {
  const { settings, update } = useWorkspace();
  const state = STATE[model.state] ?? { label: model.state, tone: "neutral" as const };
  const selected = settings.detector.source === "custom" && settings.detector.modelId === model.id;
  return (
    <li className={`model-row ${selected ? "is-selected" : ""}`} aria-label={model.name}>
      <FrameworkLogo id={model.format ?? ""} height={28} />
      <div className="model-main">
        <div className="import-title">
          <strong>{model.name}</strong>
          <Badge>{FORMAT_LABEL[model.format ?? ""] ?? model.format}</Badge>
          <Badge tone={state.tone}>{state.label}</Badge>
        </div>
        <p className="muted small">
          {model.classes.length} classes · {model.storage === "link" ? "Linked" : "Copied"}
        </p>
        {model.state !== "ready" && model.state_reason && (
          <p className="warn">
            <TriangleAlert size={14} aria-hidden /> {model.state_reason}
          </p>
        )}
        {model.runtime_status !== "ready" && <RuntimeNotice runtime={model.runtime} />}
      </div>
      <div className="import-actions">
        {model.state === "ready" && EXPORTABLE_FORMATS.includes(model.format ?? "") && <ExportOnnxButton modelId={model.id} compact />}
        {model.state === "broken" ? (
          <Button size="sm" onClick={() => onAction({ kind: "confirm", model })}>
            Review
          </Button>
        ) : (
          <Button
            size="sm"
            disabled={model.state !== "ready" || selected}
            onClick={() => update({ detector: { ...settings.detector, source: "custom", modelId: model.id, classes: [] } })}
          >
            {selected ? "In use" : "Use"}
          </Button>
        )}
        <IconButton label={`Test ${model.name}`} disabled={model.state !== "ready"} onClick={() => onAction({ kind: "test", model })}>
          <ScanSearch size={16} aria-hidden />
        </IconButton>
        <IconButton label={`Edit ${model.name}`} disabled={model.state === "copying"} onClick={() => onAction({ kind: "edit", model })}>
          <Pencil size={16} aria-hidden />
        </IconButton>
        <a className="btn btn-ghost btn-icon" aria-label={`Export model.yaml of ${model.name}`} href={absoluteUrl(`/api/v1/models/custom/${model.id}/model.yaml`)} download>
          <FileDown size={16} aria-hidden />
        </a>
        <IconButton label={`Remove ${model.name}`} onClick={() => onAction({ kind: "remove", model })}>
          <Trash2 size={16} aria-hidden />
        </IconButton>
      </div>
    </li>
  );
}

function RuntimesCard() {
  const runtimes = useRuntimes();
  const remove = useRemoveRuntime();
  const [installing, setInstalling] = useState<string | null>(null);
  return (
    <Card title="Runtimes" aria-label="Runtimes">
      <p className="muted small">Each model family runs in its own environment. Nothing is installed before you confirm.</p>
      <ul className="output-list">
        {runtimes.data?.items.map((runtime) => (
          <li key={runtime.name} className="output-row" aria-label={runtime.name}>
            <span>
              <strong>{runtime.title}</strong> <span className="muted small">{runtime.name}</span>
              {runtime.devices && <span className="muted small"> · {runtime.devices.join(", ")}</span>}
            </span>
            <span className="inline">
              <RuntimeBadge status={runtime.status} />
              {runtime.status === "ready" ? (
                <Button size="sm" loading={remove.isPending && remove.variables === runtime.name} onClick={() => remove.mutate(runtime.name)}>
                  Remove
                </Button>
              ) : (
                <Button size="sm" icon={<Download size={14} aria-hidden />} onClick={() => setInstalling(runtime.name)}>
                  {runtime.status === "installing" ? "Show progress" : "Install"}
                </Button>
              )}
            </span>
          </li>
        ))}
      </ul>
      {remove.error && (
        <p className="field-error" role="alert">
          {remove.error.message}
        </p>
      )}
      <RuntimeInstallDialog name={installing} onClose={() => setInstalling(null)} />
    </Card>
  );
}

export function MyModelsPanel() {
  const models = useModels();
  const [adding, setAdding] = useState(false);
  const [action, setAction] = useState<Action | null>(null);
  const close = () => setAction(null);
  const items = models.data?.items.filter((m) => m.origin !== "catalog") ?? [];
  return (
    <div className="stack-lg">
      <Card
        title="My models"
        aria-label="My models"
        action={
          <Button variant="primary" icon={<Plus size={16} aria-hidden />} onClick={() => setAdding(true)}>
            Add model
          </Button>
        }
      >
        {models.error && (
          <p className="field-error" role="alert">
            {models.error.message}
          </p>
        )}
        {items.length === 0 ? (
          <EmptyState title="No models yet">Add an ONNX, PyTorch, TensorFlow or TFLite model you already have.</EmptyState>
        ) : (
          <ul className="import-list">
            {items.map((model) => (
              <ModelRow key={model.id} model={model} onAction={setAction} />
            ))}
          </ul>
        )}
      </Card>
      <RuntimesCard />
      {adding && <AddModelWizard onClose={() => setAdding(false)} />}
      {action?.kind === "test" && <TestDialog model={action.model} onClose={close} />}
      {action?.kind === "edit" && <EditSpecDialog model={action.model} onClose={close} />}
      {action?.kind === "confirm" && <ConfirmChangesDialog model={action.model} onClose={close} />}
      {action?.kind === "remove" && <RemoveModelDialog model={action.model} onClose={close} />}
    </div>
  );
}
