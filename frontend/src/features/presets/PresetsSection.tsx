/** Sidebar "Presets" (FE-21): save the current setup, load, delete, export and import named presets. */
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Download, Save, Trash2, Upload } from "lucide-react";
import { useRef, useState } from "react";

import { absoluteUrl, api } from "../../api/client";
import type { PresetList, PresetOut } from "../../api/types";
import { Button, Dialog, Field, IconButton, Select } from "../../components/ui";
import { buildJobRequest } from "../../lib/jobRequest";
import { settingsFromDefinition } from "../../lib/presetSettings";
import type { Definition } from "../../lib/presetSettings";
import { useWorkspace } from "../shell/workspace";

const KEY = ["presets"] as const;

export function PresetsSection() {
  const { settings, update } = useWorkspace();
  const client = useQueryClient();
  const presets = useQuery({ queryKey: KEY, queryFn: () => api.get<PresetList>("/presets") });
  const [chosen, setChosen] = useState("");
  const [saving, setSaving] = useState(false);
  const [name, setName] = useState("");
  const [confirmDelete, setConfirmDelete] = useState(false);
  const file = useRef<HTMLInputElement>(null);
  const refresh = () => client.invalidateQueries({ queryKey: KEY });
  const items = presets.data?.items ?? [];
  const selected = items.find((p) => p.id === chosen);

  const save = useMutation({
    mutationFn: () => {
      // Presets hold no import and no secret.
      const { stages, version } = buildJobRequest({ ...settings, importId: null, roboflow: { ...settings.roboflow, apiKey: "" } });
      return api.post<{ id: string }>("/presets", { json: { name: name.trim(), definition: { version, stages } } });
    },
    onSuccess: (created) => {
      setSaving(false);
      setName("");
      setChosen(created.id);
      void refresh();
    },
  });
  const load = useMutation({
    mutationFn: (id: string) => api.get<PresetOut>(`/presets/${id}`),
    onSuccess: (preset) => update(settingsFromDefinition(preset.definition as Definition, settings)),
  });
  const remove = useMutation({
    mutationFn: (id: string) => api.delete<void>(`/presets/${id}`),
    onSuccess: () => {
      setChosen("");
      setConfirmDelete(false);
      void refresh();
    },
  });
  const importFile = useMutation({
    mutationFn: (selectedFile: File) => {
      const form = new FormData();
      form.append("file", selectedFile, selectedFile.name);
      return api.post<{ id: string }>("/presets/import", { form });
    },
    onSuccess: (created) => {
      setChosen(created.id);
      void refresh();
    },
  });

  return (
    <section className="side-section" aria-labelledby="presets-h">
      <h2 id="presets-h" className="side-title">
        Presets
      </h2>
      <div className="stack">
        {items.length > 0 && (
          <Field label="Preset">
            {(props) => (
              <Select
                {...props}
                placeholder="Choose a preset"
                value={selected?.id ?? ""}
                onValueChange={(id) => {
                  setChosen(id);
                  setConfirmDelete(false);
                  load.mutate(id);
                }}
                options={items.map((p) => ({ value: p.id, label: p.name }))}
              />
            )}
          </Field>
        )}
        <div className="inline preset-actions">
          <Button size="sm" icon={<Save size={14} aria-hidden />} onClick={() => setSaving(true)}>
            Save
          </Button>
          <Button size="sm" icon={<Upload size={14} aria-hidden />} onClick={() => file.current?.click()}>
            Import
          </Button>
          <input
            ref={file}
            type="file"
            accept=".json"
            aria-label="Preset file"
            className="visually-hidden"
            tabIndex={-1}
            onChange={(e) => {
              const picked = e.target.files?.[0];
              if (picked) importFile.mutate(picked);
              e.target.value = "";
            }}
          />
          {selected && (
            <>
              <a className="btn btn-ghost btn-icon" aria-label={`Export preset ${selected.name}`} href={absoluteUrl(`/api/v1/presets/${selected.id}/export`)} download>
                <Download size={16} aria-hidden />
              </a>
              <IconButton
                label={confirmDelete ? `Confirm deleting ${selected.name}` : `Delete preset ${selected.name}`}
                variant={confirmDelete ? "danger" : "ghost"}
                onClick={() => (confirmDelete ? remove.mutate(selected.id) : setConfirmDelete(true))}
              >
                <Trash2 size={16} aria-hidden />
              </IconButton>
            </>
          )}
        </div>
        {[load.error, remove.error, importFile.error].map(
          (error, index) =>
            error && (
              <p key={index} className="field-error" role="alert">
                {error.message}
              </p>
            ),
        )}
      </div>
      <Dialog
        open={saving}
        onOpenChange={setSaving}
        title="Save preset"
        footer={
          <>
            <Button onClick={() => setSaving(false)}>Cancel</Button>
            <Button variant="primary" disabled={!name.trim()} loading={save.isPending} onClick={() => save.mutate()}>
              Save preset
            </Button>
          </>
        }
      >
        <Field label="Preset name" hint="Saves the model, pre-processing, split and formats. Never the import or a key." error={save.error?.message}>
          {(props) => <input {...props} value={name} onChange={(e) => setName(e.target.value)} />}
        </Field>
      </Dialog>
    </section>
  );
}
