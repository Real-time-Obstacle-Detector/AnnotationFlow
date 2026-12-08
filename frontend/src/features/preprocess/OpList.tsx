/** An ordered list of ops (enhance chain or augment copies): add from a catalogue, reorder, edit params, remove. */
import { ArrowDown, ArrowUp, Plus, Trash2 } from "lucide-react";
import type { ReactNode } from "react";

import type { OpStep } from "../../api/types";
import { IconButton, Select } from "../../components/ui";
import { ParamsForm, schemaDefaults } from "./ParamsForm";
import type { ParamsSchema } from "./ParamsForm";

export interface CatalogOp {
  id: string;
  title: string;
  params_schema: Record<string, unknown>;
  hint?: string | null;
}

interface Props {
  catalog: CatalogOp[];
  steps: OpStep[];
  onChange: (steps: OpStep[]) => void;
  reorder?: boolean;
  /** Extra controls under each row's params (for example a per-op preview). */
  rowExtra?: (step: OpStep, index: number) => ReactNode;
}

export function OpList({ catalog, steps, onChange, reorder = false, rowExtra }: Props) {
  const find = (id: string) => catalog.find((c) => c.id === id);
  const move = (index: number, by: -1 | 1) => {
    const next = [...steps];
    const [item] = next.splice(index, 1);
    if (item) next.splice(index + by, 0, item);
    onChange(next);
  };
  const patch = (index: number, params: Record<string, unknown>) => onChange(steps.map((s, i) => (i === index ? { ...s, params } : s)));
  const add = (id: string) => {
    const entry = find(id);
    if (entry) onChange([...steps, { op: id, params: schemaDefaults(entry.params_schema as ParamsSchema) }]);
  };

  return (
    <div className="stack">
      <ol className="op-list">
        {steps.map((step, index) => {
          const entry = find(step.op);
          return (
            <li key={`${step.op}-${index}`} className="op-row">
              <div className="op-head">
                <strong>{entry?.title ?? step.op}</strong>
                <span className="op-actions">
                  {reorder && (
                    <>
                      <IconButton label={`Move ${entry?.title ?? step.op} up`} disabled={index === 0} onClick={() => move(index, -1)}>
                        <ArrowUp size={14} aria-hidden />
                      </IconButton>
                      <IconButton label={`Move ${entry?.title ?? step.op} down`} disabled={index === steps.length - 1} onClick={() => move(index, 1)}>
                        <ArrowDown size={14} aria-hidden />
                      </IconButton>
                    </>
                  )}
                  <IconButton label={`Remove ${entry?.title ?? step.op}`} onClick={() => onChange(steps.filter((_, i) => i !== index))}>
                    <Trash2 size={14} aria-hidden />
                  </IconButton>
                </span>
              </div>
              {entry?.hint && <p className="muted small">{entry.hint}</p>}
              <ParamsForm schema={entry?.params_schema as ParamsSchema} values={step.params} onChange={(params) => patch(index, params)} />
              {rowExtra?.(step, index)}
            </li>
          );
        })}
      </ol>
      <div className="op-add">
        <Select
          aria-label="Add an operation"
          value=""
          placeholder="Add an operation"
          onValueChange={add}
          options={catalog.map((c) => ({ value: c.id, label: c.title }))}
        />
        <Plus size={14} aria-hidden />
      </div>
    </div>
  );
}
