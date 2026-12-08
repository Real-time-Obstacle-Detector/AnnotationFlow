/** "Refine boxes with SAM": tightens any detector's boxes with a downloaded SAM 2.1 model. */
import { useModels } from "../../api/modelHooks";
import { Button, Field, Select, Switch } from "../../components/ui";
import { useWorkspace } from "../shell/workspace";

export function RefineSetting({ onBrowse }: { onBrowse: () => void }) {
  const { settings, update } = useWorkspace();
  const models = useModels();
  const ready = models.data?.items.filter((m) => m.origin === "catalog" && m.catalog_id?.startsWith("sam") && m.state === "ready") ?? [];
  const { detector } = settings;
  const set = (refine: string | null) => update({ detector: { ...detector, refine } });
  return (
    <div className="stack">
      <Switch label="Refine boxes with SAM" checked={!!detector.refine} disabled={!detector.refine && ready.length === 0} onCheckedChange={(on) => set(on ? (ready[0]?.catalog_id ?? null) : null)} />
      {detector.refine && ready.length > 1 && (
        <Field label="SAM model">
          {(props) => <Select {...props} value={detector.refine!} onValueChange={set} options={ready.map((m) => ({ value: m.catalog_id!, label: m.name }))} />}
        </Field>
      )}
      {!detector.refine && models.data && ready.length === 0 && (
        <Button size="sm" variant="ghost" onClick={onBrowse}>
          Download a SAM model first
        </Button>
      )}
    </div>
  );
}
