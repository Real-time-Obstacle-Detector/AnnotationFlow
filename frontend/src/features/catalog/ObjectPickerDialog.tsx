/** Which of the model's objects to annotate, with global and per-class thresholds (D26). */
import { useState } from "react";

import { Button, Dialog, Slider } from "../../components/ui";

export interface Picked {
  /** Empty means every class. */
  classes: string[];
  conf: number;
  iou: number;
  perClassConf: Record<string, number>;
}

interface Props {
  title: string;
  names: string[];
  initial: Picked;
  onCancel: () => void;
  onApply: (picked: Picked) => void;
}

export function ObjectPickerDialog({ title, names, initial, onCancel, onApply }: Props) {
  const [selected, setSelected] = useState(() => new Set(initial.classes.length ? initial.classes : names));
  const [conf, setConf] = useState(initial.conf);
  const [iou, setIou] = useState(initial.iou);
  const [perClass, setPerClass] = useState(initial.perClassConf);
  const [search, setSearch] = useState("");
  const shown = names.filter((n) => n.toLowerCase().includes(search.trim().toLowerCase()));
  const toggle = (name: string) => {
    const next = new Set(selected);
    if (!next.delete(name)) next.add(name);
    setSelected(next);
  };
  const apply = () =>
    onApply({
      classes: selected.size === names.length ? [] : names.filter((n) => selected.has(n)),
      conf,
      iou,
      perClassConf: Object.fromEntries(Object.entries(perClass).filter(([n]) => selected.has(n))),
    });

  return (
    <Dialog
      open
      onOpenChange={(open) => !open && onCancel()}
      title={title}
      footer={
        <>
          <span className="small muted">
            {selected.size} of {names.length} selected
          </span>
          <Button onClick={onCancel}>Cancel</Button>
          <Button variant="primary" disabled={selected.size === 0} onClick={apply}>
            Use these objects
          </Button>
        </>
      }
    >
      <div className="stack">
        <Slider label="Confidence" value={conf} onValueChange={setConf} format={(v) => v.toFixed(2)} />
        <Slider label="NMS IoU" value={iou} onValueChange={setIou} format={(v) => v.toFixed(2)} />
        <div className="inline">
          <input type="search" aria-label="Search objects" placeholder="Search objects" value={search} onChange={(e) => setSearch(e.target.value)} />
          <Button size="sm" onClick={() => setSelected(new Set(names))}>
            Select all
          </Button>
          <Button size="sm" onClick={() => setSelected(new Set())}>
            Select none
          </Button>
        </div>
        <ul className="picker">
          {shown.map((name) => (
            <li key={name}>
              <label className="check">
                <input type="checkbox" checked={selected.has(name)} onChange={() => toggle(name)} />
                {name}
              </label>
              <input
                type="number"
                min={0}
                max={1}
                step={0.05}
                aria-label={`Minimum confidence for ${name}`}
                placeholder={conf.toFixed(2)}
                disabled={!selected.has(name)}
                value={perClass[name] ?? ""}
                onChange={(e) => {
                  const next = { ...perClass };
                  const value = Number(e.target.value);
                  if (e.target.value === "" || !(value >= 0 && value <= 1)) delete next[name];
                  else next[name] = value;
                  setPerClass(next);
                }}
              />
            </li>
          ))}
        </ul>
      </div>
    </Dialog>
  );
}
