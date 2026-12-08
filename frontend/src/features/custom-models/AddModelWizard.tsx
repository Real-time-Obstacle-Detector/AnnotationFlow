/** "Add your model" (FE-13 to FE-15): framework, file, details, then a test run of the saved model. */
import { Code2, TriangleAlert, Wand2 } from "lucide-react";
import { useState } from "react";

import { ApiError } from "../../api/client";
import { useInspect, useRegisterModel, useSaveSpec } from "../../api/modelHooks";
import type { InspectOut } from "../../api/types";
import { Badge, Button, Dialog } from "../../components/ui";
import { FileStep } from "./FileStep";
import { FORMAT_LABEL, FrameworkLogo, FRAMEWORKS } from "./frameworks";
import { RuntimeNotice } from "./RuntimeInstall";
import { SpecForm } from "./SpecForm";
import { toDraft, toPayload } from "./specDraft";
import type { SpecDraft } from "./specDraft";
import { TestPanel } from "./TestPanel";
import { TrustDialog } from "./TrustDialog";

type Step = "framework" | "file" | "details" | "test";
const STEPS: { id: Step; label: string }[] = [
  { id: "framework", label: "Framework" },
  { id: "file", label: "File" },
  { id: "details", label: "Details" },
  { id: "test", label: "Test" },
];

function Facts({ found }: { found: InspectOut }) {
  const tensors = (label: string, list: InspectOut["facts"]["inputs"]) =>
    (list ?? []).map((t) => (
      <li key={`${label}-${t.name}`}>
        {label} <code>{t.name}</code> {JSON.stringify(t.shape)} {t.dtype}
      </li>
    ));
  return (
    <div className="stack facts">
      <p className="inline">
        <Badge tone="info">Detected</Badge> <strong>{FORMAT_LABEL[found.format] ?? found.format}</strong>
      </p>
      <ul className="plain-list">
        {tensors("Input", found.facts.inputs)}
        {tensors("Output", found.facts.outputs)}
        {Object.entries(found.facts.metadata ?? {})
          .filter(([key]) => key !== "names")
          .slice(0, 8)
          .map(([key, value]) => (
            <li key={key}>
              {key}: {String(value).slice(0, 80)}
            </li>
          ))}
      </ul>
      {found.confidence.layout !== "certain" && (
        <p className="warn">Check the output layout: {found.layout_reason}.</p>
      )}
      {found.warnings?.map((warning) => (
        <p key={warning} className="warn">
          <TriangleAlert size={14} aria-hidden /> {warning}
        </p>
      ))}
    </div>
  );
}

export function AddModelWizard({ onClose }: { onClose: () => void }) {
  const [step, setStep] = useState<Step>("framework");
  const [framework, setFramework] = useState<string | null>(null);
  const [path, setPath] = useState("");
  const [uploaded, setUploaded] = useState(false);
  const [adapterPath, setAdapterPath] = useState("");
  const [found, setFound] = useState<InspectOut | null>(null);
  const [draft, setDraft] = useState<SpecDraft | null>(null);
  const [linkMode, setLinkMode] = useState<"copy" | "link">("copy");
  const [trustCode, setTrustCode] = useState(false);
  const [askTrust, setAskTrust] = useState(false);
  const [modelId, setModelId] = useState<string | null>(null);
  const inspect = useInspect();
  const register = useRegisterModel();
  const save = useSaveSpec();
  const adapter = framework === "torch_adapter";

  const runInspect = (deep = false) =>
    inspect.mutate(
      { path, framework_hint: framework, adapter_path: adapter ? adapterPath : null, deep },
      {
        onSuccess: (result) => {
          setFound(result);
          const next = toDraft(result.suggested_spec);
          // A second, deeper look keeps what the user typed and only fills in what was unknown.
          setDraft((previous) =>
            deep && previous ? { ...previous, classes: next.classes.length ? next.classes : previous.classes } : next,
          );
          setStep("details");
        },
      },
    );

  const submit = (adapterTrust?: { sha256: string; confirmed: boolean }) => {
    if (!draft) return;
    if (modelId) {
      save.mutate({ modelId, spec: toPayload(draft) }, { onSuccess: () => setStep("test") });
      return;
    }
    if (adapter && !adapterTrust) {
      setAskTrust(true);
      return;
    }
    register.mutate(
      {
        path,
        link_mode: uploaded ? "copy" : linkMode,
        spec: toPayload(draft),
        adapter_path: adapter ? adapterPath : null,
        adapter_trust: adapterTrust,
        trust_code: trustCode,
      },
      {
        onSuccess: (done) => {
          setAskTrust(false);
          setModelId(done.model_id);
          setStep("test");
        },
      },
    );
  };

  const choose = (id: string | null) => {
    setFramework(id);
    setFound(null);
    inspect.reset();
    setStep("file");
  };

  const needsAdapter = inspect.error instanceof ApiError && inspect.error.code === "state_dict_needs_adapter";
  const classesMissing = !draft || draft.classes.filter((c) => c.trim()).length === 0;
  const canSubmit = !!draft?.name.trim() && !classesMissing && (!found?.needs_code_trust || trustCode || !!modelId);

  return (
    <>
      <Dialog open onOpenChange={(open) => !open && onClose()} title="Add your model">
        <ol className="wizard-steps" aria-label="Steps">
          {STEPS.map((s) => (
            <li key={s.id} aria-current={s.id === step ? "step" : undefined}>
              {s.label}
            </li>
          ))}
        </ol>

        {step === "framework" && (
          <div className="stack">
            <div className="tiles">
              {FRAMEWORKS.map((f) => (
                <button key={f.id} type="button" className="tile" onClick={() => choose(f.id)}>
                  <FrameworkLogo id={f.id} height={32} />
                  <strong>{f.title}</strong>
                  <span className="muted small">{f.accepts}</span>
                </button>
              ))}
            </div>
            <Button variant="ghost" icon={<Wand2 size={16} aria-hidden />} onClick={() => choose(null)}>
              Detect automatically
            </Button>
          </div>
        )}

        {step === "file" && (
          <div className="stack">
            <FileStep
              label={adapter ? "Weights file" : "Model file or folder"}
              value={path}
              onChange={(next, wasUploaded) => {
                setPath(next);
                setUploaded(wasUploaded);
              }}
            />
            {adapter && <FileStep label="adapter.py" value={adapterPath} onChange={setAdapterPath} />}
            {inspect.error && (
              <p className="field-error" role="alert">
                {inspect.error.message}
              </p>
            )}
            {needsAdapter && (
              <Button icon={<Code2 size={16} aria-hidden />} onClick={() => choose("torch_adapter")}>
                Add an adapter.py for these weights
              </Button>
            )}
            <footer className="dialog-foot">
              <Button onClick={() => setStep("framework")}>Back</Button>
              <Button variant="primary" loading={inspect.isPending} disabled={!path || (adapter && !adapterPath)} onClick={() => runInspect()}>
                Inspect
              </Button>
            </footer>
          </div>
        )}

        {step === "details" && found && draft && (
          <div className="stack">
            <div className="two-col">
              <div className="stack">
                <Facts found={found} />
                <RuntimeNotice runtime={found.runtime} />
                {found.can_probe && (
                  <Button size="sm" loading={inspect.isPending} onClick={() => runInspect(true)}>
                    Load the file to read class names
                  </Button>
                )}
                {!modelId && (
                  <fieldset className="spec-group">
                    <legend className="field-label">Storage</legend>
                    <label className="check">
                      <input type="radio" name="storage" checked={uploaded || linkMode === "copy"} onChange={() => setLinkMode("copy")} />
                      Copy into the app
                    </label>
                    <label className="check">
                      <input type="radio" name="storage" disabled={uploaded} checked={!uploaded && linkMode === "link"} onChange={() => setLinkMode("link")} />
                      Link to the original path
                    </label>
                  </fieldset>
                )}
                {!modelId && found.needs_code_trust && (
                  <label className="check trust-line">
                    <input type="checkbox" checked={trustCode} onChange={(e) => setTrustCode(e.target.checked)} />
                    Loading this file can run code stored inside it. I trust where it came from.
                  </label>
                )}
              </div>
              <SpecForm draft={draft} onChange={setDraft} />
            </div>
            {[register.error, save.error].map(
              (error, index) =>
                error && (
                  <p key={index} className="field-error" role="alert">
                    {error.message}
                  </p>
                ),
            )}
            <footer className="dialog-foot">
              {!modelId && <Button onClick={() => setStep("file")}>Back</Button>}
              <Button variant="primary" disabled={!canSubmit} loading={register.isPending || save.isPending} onClick={() => submit()}>
                {modelId ? "Save changes" : "Add model"}
              </Button>
            </footer>
          </div>
        )}

        {step === "test" && modelId && (
          <div className="stack">
            <p className="ok">Saved under My models.</p>
            <TestPanel modelId={modelId} />
            <footer className="dialog-foot">
              <Button onClick={() => setStep("details")}>Edit details</Button>
              <Button variant="primary" onClick={onClose}>
                Done
              </Button>
            </footer>
          </div>
        )}
      </Dialog>
      <TrustDialog
        open={askTrust}
        adapter={found?.adapter}
        busy={register.isPending}
        error={register.error?.message}
        onCancel={() => setAskTrust(false)}
        onTrust={submit}
      />
    </>
  );
}
