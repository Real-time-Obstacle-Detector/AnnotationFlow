/** Builds a parameter form from a JSON schema: number ranges become sliders, booleans switches, enums selects. */
import { Select, Slider, Switch } from "../../components/ui";

export interface SchemaProperty {
  type?: string;
  title?: string;
  description?: string;
  default?: unknown;
  minimum?: number;
  maximum?: number;
  enum?: (string | number)[];
  step?: number;
  anyOf?: SchemaProperty[];
}

export interface ParamsSchema {
  properties?: Record<string, SchemaProperty>;
}

/** Resolve `anyOf: [x, null]` to `x`; the form never offers null (an unset value uses the default). */
function resolve(prop: SchemaProperty): SchemaProperty {
  const branch = prop.anyOf?.find((p) => p.type !== "null");
  return branch ? { ...prop, ...branch, anyOf: undefined } : prop;
}

/** Default values of every property that has one. */
export function schemaDefaults(schema: ParamsSchema | undefined): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [key, prop] of Object.entries(schema?.properties ?? {})) {
    if (prop.default !== undefined && prop.default !== null) out[key] = prop.default;
  }
  return out;
}

const label = (key: string, prop: SchemaProperty) => prop.title ?? key.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());

interface Props {
  schema: ParamsSchema | undefined;
  values: Record<string, unknown>;
  onChange: (values: Record<string, unknown>) => void;
}

export function ParamsForm({ schema, values, onChange }: Props) {
  const entries = Object.entries(schema?.properties ?? {});
  if (!entries.length) return <p className="muted small">No settings.</p>;
  const set = (key: string, value: unknown) => onChange({ ...values, [key]: value });
  return (
    <div className="stack params-form">
      {entries.map(([key, raw]) => {
        const prop = resolve(raw);
        const value = values[key] ?? prop.default;
        const name = label(key, raw);
        const hint = prop.description ? <p className="field-hint">{prop.description}</p> : null;
        if (prop.enum) {
          return (
            <div key={key} className="field">
              <span className="field-label" id={`pf-${key}`}>{name}</span>
              <Select
                aria-label={name}
                value={String(value ?? "")}
                onValueChange={(v) => set(key, typeof prop.enum?.[0] === "number" ? Number(v) : v)}
                options={prop.enum.map((o) => ({ value: String(o), label: String(o) }))}
              />
              {hint}
            </div>
          );
        }
        if (prop.type === "boolean") {
          return (
            <div key={key}>
              <Switch label={name} checked={Boolean(value)} onCheckedChange={(v) => set(key, v)} />
              {hint}
            </div>
          );
        }
        if (prop.type === "number" || prop.type === "integer") {
          const integer = prop.type === "integer";
          const min = prop.minimum ?? 0;
          const max = prop.maximum ?? Math.max(1, Number(value) * 2);
          const step = prop.step ?? (integer ? 1 : max - min <= 2 ? 0.05 : max - min <= 20 ? 0.1 : 1);
          return (
            <div key={key}>
              <Slider
                label={name}
                value={Number(value ?? min)}
                min={min}
                max={max}
                step={step}
                onValueChange={(v) => set(key, integer ? Math.round(v) : v)}
                format={(v) => (integer ? String(Math.round(v)) : v.toFixed(step < 0.1 ? 2 : 1))}
              />
              {hint}
            </div>
          );
        }
        return null;
      })}
    </div>
  );
}
