/** Open-vocabulary object picker (D15): type objects as chips, start from suggestions, set thresholds. */
import { X } from "lucide-react";
import { useState } from "react";

import { Button, Dialog, Slider } from "../../components/ui";

const RECENT_KEY = "annotationflow.prompts";
const RECENT_LIMIT = 30;

export interface Prompted {
  prompts: string[];
  conf: number;
  iou: number;
  textConf: number | null;
  perClassConf: Record<string, number>;
}

export function recentPrompts(): string[] {
  try {
    const stored: unknown = JSON.parse(localStorage.getItem(RECENT_KEY) ?? "[]");
    return Array.isArray(stored) ? stored.filter((p): p is string => typeof p === "string") : [];
  } catch {
    return [];
  }
}

function remember(prompts: string[]): void {
  localStorage.setItem(RECENT_KEY, JSON.stringify([...new Set([...prompts, ...recentPrompts()])].slice(0, RECENT_LIMIT)));
}

interface Props {
  title: string;
  /** `grounding` adds a text threshold; `noScores` hides confidence (Florence-2 reports none). */
  kind: "grounding" | "noScores" | "scored";
  suggestions: Record<string, string[]>;
  initial: Prompted;
  onCancel: () => void;
  onApply: (picked: Prompted) => void;
}

const SUGGESTION_LABEL: Record<string, string> = { recent: "Recent", coco: "Common objects", rod: "Street obstacles" };

export function PromptPickerDialog({ title, kind, suggestions, initial, onCancel, onApply }: Props) {
  const [prompts, setPrompts] = useState(initial.prompts);
  const [draft, setDraft] = useState("");
  const [conf, setConf] = useState(initial.conf);
  const [iou, setIou] = useState(initial.iou);
  const [textConf, setTextConf] = useState(initial.textConf ?? 0.25);
  const [perClass, setPerClass] = useState(initial.perClassConf);
  const lists: Record<string, string[]> = { recent: recentPrompts(), ...suggestions };
  const names = Object.keys(lists).filter((key) => lists[key]?.length);
  const [tab, setTab] = useState(names[0] ?? "coco");
  const has = (name: string) => prompts.some((p) => p.toLowerCase() === name.toLowerCase());
  const add = (text: string) => {
    const added = text
      .split(",")
      .map((part) => part.trim())
      .filter((part) => part && !has(part));
    if (added.length) setPrompts((list) => [...list, ...added]);
    setDraft("");
  };
  const apply = () => {
    remember(prompts);
    onApply({
      prompts,
      conf,
      iou,
      textConf: kind === "grounding" ? textConf : null,
      perClassConf: Object.fromEntries(Object.entries(perClass).filter(([name]) => prompts.includes(name))),
    });
  };

  return (
    <Dialog
      open
      onOpenChange={(open) => !open && onCancel()}
      title={title}
      footer={
        <>
          <Button onClick={onCancel}>Cancel</Button>
          <Button variant="primary" disabled={prompts.length === 0} onClick={apply}>
            Find these objects
          </Button>
        </>
      }
    >
      <div className="stack">
        <form
          className="inline"
          onSubmit={(event) => {
            event.preventDefault();
            add(draft);
          }}
        >
          <input aria-label="Object to find" placeholder="Type an object, then press Enter" value={draft} onChange={(e) => setDraft(e.target.value)} />
          <Button type="submit" size="sm" disabled={!draft.trim()}>
            Add
          </Button>
        </form>
        <ul className="prompt-chips" aria-label="Objects to find">
          {prompts.map((name) => (
            <li key={name}>
              <span>{name}</span>
              {kind !== "noScores" && (
                <input
                  type="number"
                  min={0}
                  max={1}
                  step={0.05}
                  aria-label={`Minimum confidence for ${name}`}
                  placeholder={conf.toFixed(2)}
                  value={perClass[name] ?? ""}
                  onChange={(e) => {
                    const next = { ...perClass };
                    const value = Number(e.target.value);
                    if (e.target.value === "" || !(value >= 0 && value <= 1)) delete next[name];
                    else next[name] = value;
                    setPerClass(next);
                  }}
                />
              )}
              <button type="button" className="chip-remove" aria-label={`Remove ${name}`} onClick={() => setPrompts((list) => list.filter((p) => p !== name))}>
                <X size={12} aria-hidden />
              </button>
            </li>
          ))}
        </ul>
        {kind === "noScores" ? (
          <p className="muted small">This model gives no confidence scores, so every box it returns is kept.</p>
        ) : (
          <Slider label="Confidence" value={conf} onValueChange={setConf} format={(v) => v.toFixed(2)} />
        )}
        {kind === "grounding" && <Slider label="Text confidence" value={textConf} onValueChange={setTextConf} format={(v) => v.toFixed(2)} />}
        <Slider label="NMS IoU" value={iou} onValueChange={setIou} format={(v) => v.toFixed(2)} />
        <div className="inline">
          {names.map((key) => (
            <button key={key} type="button" className={`chip ${tab === key ? "is-active" : ""}`} aria-pressed={tab === key} onClick={() => setTab(key)}>
              {SUGGESTION_LABEL[key] ?? key}
            </button>
          ))}
        </div>
        <ul className="object-chips">
          {(lists[tab] ?? []).map((name) => (
            <li key={name}>
              <button type="button" disabled={has(name)} onClick={() => add(name)}>
                {name}
              </button>
            </li>
          ))}
        </ul>
      </div>
    </Dialog>
  );
}
