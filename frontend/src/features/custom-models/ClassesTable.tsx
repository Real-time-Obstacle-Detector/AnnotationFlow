/** Editable class names in id order, with import from `labels.txt` or `data.yaml`. */
import { Plus, Trash2, Upload } from "lucide-react";
import { useRef } from "react";

import { Button, IconButton } from "../../components/ui";
import { parseClassFile } from "./specDraft";

export function ClassesTable({ classes, onChange }: { classes: string[]; onChange: (classes: string[]) => void }) {
  const file = useRef<HTMLInputElement>(null);
  const importFile = async (selected: File | undefined) => {
    if (!selected) return;
    const names = parseClassFile(selected.name, await selected.text());
    if (names.length) onChange(names);
  };
  return (
    <fieldset className="classes">
      <legend className="field-label">Classes ({classes.length})</legend>
      {classes.length === 0 && <p className="warn">Add at least one class name, in the model&apos;s id order.</p>}
      <div className="classes-scroll">
        <table>
          <tbody>
            {classes.map((name, index) => (
              <tr key={index}>
                <th scope="row">{index}</th>
                <td>
                  <input
                    aria-label={`Class ${index}`}
                    value={name}
                    onChange={(e) => onChange(classes.map((c, i) => (i === index ? e.target.value : c)))}
                  />
                </td>
                <td>
                  <IconButton label={`Remove class ${index}`} onClick={() => onChange(classes.filter((_, i) => i !== index))}>
                    <Trash2 size={14} aria-hidden />
                  </IconButton>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="inline">
        <Button size="sm" icon={<Plus size={14} aria-hidden />} onClick={() => onChange([...classes, ""])}>
          Add class
        </Button>
        <Button size="sm" icon={<Upload size={14} aria-hidden />} onClick={() => file.current?.click()}>
          Import labels
        </Button>
        <input
          ref={file}
          type="file"
          accept=".txt,.yaml,.yml"
          aria-label="Labels file"
          className="visually-hidden"
          onChange={(e) => {
            void importFile(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
      </div>
    </fieldset>
  );
}
