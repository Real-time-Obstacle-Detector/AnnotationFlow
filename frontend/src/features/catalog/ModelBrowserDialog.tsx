/** "Choose a model": the catalog with filters, search and keyboard navigation; a row opens its card. */
import { CircleCheck, Download } from "lucide-react";
import { useState } from "react";
import type { KeyboardEvent } from "react";

import { useCatalog } from "../../api/catalogHooks";
import type { CatalogItem } from "../../api/types";
import { Badge, Dialog, Field, Select } from "../../components/ui";
import { formatBytes } from "../../lib/format";
import { ModelCardDialog } from "./ModelCardDialog";
import { BrandLogo, FAMILY_LABEL, LicenseBadge } from "./shared";

export interface Filters {
  q: string;
  family: string;
  task: string;
  license: string;
  runtime: string;
  state: string;
}

export const NO_FILTERS: Filters = { q: "", family: "all", task: "all", license: "all", runtime: "all", state: "all" };

export function filterCatalog(items: CatalogItem[], filters: Filters): CatalogItem[] {
  const needle = filters.q.trim().toLowerCase();
  return items.filter(
    (m) =>
      (filters.family === "all" || m.family === filters.family) &&
      (filters.task === "all" || m.task === filters.task) &&
      (filters.license === "all" || m.license.group === filters.license) &&
      (filters.runtime === "all" || m.runtime === filters.runtime) &&
      (filters.state === "all" || (filters.state === "ready" ? m.state === "ready" : m.state !== "ready")) &&
      (!needle || m.name.toLowerCase().includes(needle)),
  );
}

const choices = (all: string, entries: [string, string][]) => [{ value: "all", label: all }, ...entries.map(([value, label]) => ({ value, label }))];

function State({ model }: { model: CatalogItem }) {
  if (model.state === "ready")
    return (
      <Badge tone="success">
        <CircleCheck size={12} aria-hidden /> Ready
      </Badge>
    );
  if (model.state === "partial" && model.progress) {
    return <Badge tone="accent">{Math.floor((model.progress.bytes_done / model.progress.bytes_total) * 100)}%</Badge>;
  }
  if (model.state === "broken" || model.state === "missing") return <Badge tone="error">Damaged</Badge>;
  return <Download size={16} aria-label="Not downloaded" />;
}

function moveFocus(event: KeyboardEvent<HTMLUListElement>) {
  if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
  event.preventDefault();
  const rows = [...event.currentTarget.querySelectorAll<HTMLButtonElement>("button")];
  const at = rows.indexOf(document.activeElement as HTMLButtonElement);
  rows[Math.min(rows.length - 1, Math.max(0, at + (event.key === "ArrowDown" ? 1 : -1)))]?.focus();
}

export function ModelBrowserDialog({ onClose }: { onClose: () => void }) {
  const catalog = useCatalog();
  const [filters, setFilters] = useState(NO_FILTERS);
  const [openId, setOpenId] = useState<string | null>(null);
  const items = catalog.data?.items ?? [];
  const shown = filterCatalog(items, filters);
  const families = [...new Set(items.map((m) => m.family))];
  const runtimes = [...new Set(items.map((m) => m.runtime))];
  const set = (patch: Partial<Filters>) => setFilters((f) => ({ ...f, ...patch }));
  const select = (label: string, key: keyof Filters, options: { value: string; label: string }[]) => (
    <Field label={label}>{(props) => <Select {...props} value={filters[key]} onValueChange={(v) => set({ [key]: v })} options={options} />}</Field>
  );

  if (openId) return <ModelCardDialog id={openId} onClose={() => setOpenId(null)} onUsed={onClose} />;
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()} title="Choose a model">
      <div className="browser-layout">
        <div className="stack">
          <input type="search" aria-label="Search models" placeholder="Search models" value={filters.q} onChange={(e) => set({ q: e.target.value })} />
          {select("Family", "family", choices("All families", families.map((f) => [f, FAMILY_LABEL[f] ?? f])))}
          {select("Task", "task", choices("All tasks", [["detect", "Fixed classes"], ["open_vocab_detect", "Type your own"], ["segment_assist", "Box refinement"]]))}
          {select("Licence", "license", choices("All licences", [["permissive", "Apache / MIT"], ["agpl", "AGPL"], ["other", "Other"]]))}
          {select("Runtime", "runtime", choices("All runtimes", runtimes.map((r) => [r, r])))}
          {select("State", "state", choices("Any state", [["ready", "Ready"], ["missing", "Not downloaded"]]))}
        </div>
        <div>
          {catalog.error && (
            <p className="field-error" role="alert">
              {catalog.error.message}
            </p>
          )}
          {catalog.data && shown.length === 0 && <p className="muted">No model matches these filters.</p>}
          <ul className="catalog-list" onKeyDown={moveFocus} aria-label="Models">
            {shown.map((model) => (
              <li key={model.id}>
                <button type="button" className="catalog-row" onClick={() => setOpenId(model.id)}>
                  <BrandLogo id={model.publisher.logo} height={24} />
                  <span className="catalog-main">
                    <strong>{model.name}</strong>
                    <span className="muted small">{model.summary}</span>
                  </span>
                  <LicenseBadge license={model.license} />
                  <span className="small muted">{formatBytes(model.size_bytes)}</span>
                  <State model={model} />
                </button>
              </li>
            ))}
          </ul>
        </div>
      </div>
    </Dialog>
  );
}
