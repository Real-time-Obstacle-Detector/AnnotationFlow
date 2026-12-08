/** Statistics: split pie, three status cards (duplicated, failed, skipped) and per-class bars. */
import { Copy, OctagonX, SkipForward } from "lucide-react";
import { Bar, BarChart, Cell, Legend, Pie, PieChart, ResponsiveContainer, Tooltip as ChartTooltip, XAxis, YAxis } from "recharts";
import type { ReactNode } from "react";

import { useStats } from "../../api/hooks";
import type { StatsOut } from "../../api/types";
import { Card, EmptyState } from "../../components/ui";
import { formatSeconds, titleCase } from "../../lib/format";

export const SPLIT_COLORS: Record<string, string> = {
  train: "var(--chart-train)",
  valid: "var(--chart-valid)",
  test: "var(--chart-test)",
  not_annotated: "var(--chart-not-annotated)",
  pending: "var(--chart-pending)",
};
const SPLIT_LABELS: Record<string, string> = {
  train: "Train",
  valid: "Validation",
  test: "Test",
  not_annotated: "No objects found",
  pending: "Not processed yet",
};

export function SplitPie({ split }: { split: StatsOut["split"] }) {
  const data = Object.entries(split)
    .map(([key, value]) => ({ key, name: SPLIT_LABELS[key] ?? titleCase(key), value: Number(value) }))
    .filter((d) => d.value > 0);
  const total = data.reduce((sum, d) => sum + d.value, 0);
  if (total === 0) return <EmptyState title="Nothing to chart yet" />;
  return (
    <figure className="pie" aria-label="Images per split">
      {/* The legend beside it says everything the chart shows, so the drawing is hidden from assistive tools. */}
      <div aria-hidden="true">
      <PieChart width={320} height={260}>
        <Pie rootTabIndex={-1} data={data} dataKey="value" nameKey="name" innerRadius={55} outerRadius={95} paddingAngle={1} isAnimationActive={false} stroke="var(--color-bg)">
          {data.map((d) => (
            <Cell key={d.key} fill={SPLIT_COLORS[d.key] ?? "var(--color-text-muted)"} />
          ))}
        </Pie>
        <ChartTooltip />
      </PieChart>
      </div>
      <ul className="legend">
        {data.map((d) => (
          <li key={d.key}>
            <span className="swatch" style={{ background: SPLIT_COLORS[d.key] ?? "var(--color-text-muted)" }} aria-hidden />
            {d.name}: <strong>{d.value}</strong> ({Math.round((d.value / total) * 100)}%)
          </li>
        ))}
      </ul>
    </figure>
  );
}

export interface StatusCardProps {
  kind: "duplicated" | "failed" | "skipped";
  count: number;
  reasons?: Record<string, number>;
  onOpen: (kind: StatusCardProps["kind"]) => void;
}

const CARD_META: Record<StatusCardProps["kind"], { title: string; icon: ReactNode }> = {
  duplicated: { title: "Duplicated", icon: <Copy size={18} aria-hidden /> },
  failed: { title: "Failed", icon: <OctagonX size={18} aria-hidden /> },
  skipped: { title: "Skipped", icon: <SkipForward size={18} aria-hidden /> },
};

export function StatusCard({ kind, count, reasons, onOpen }: StatusCardProps) {
  const meta = CARD_META[kind];
  const entries = Object.entries(reasons ?? {});
  return (
    <button type="button" className={`status-card status-${kind}`} onClick={() => onOpen(kind)}>
      <span className="status-head">
        {meta.icon}
        {meta.title}
      </span>
      <span className="status-count">{count}</span>
      {entries.length > 0 && (
        <span className="status-reasons">{entries.map(([reason, n]) => `${n} ${reason.replace(/_/g, " ")}`).join(", ")}</span>
      )}
      <span className="visually-hidden">Show these log lines</span>
    </button>
  );
}

export function ClassBars({ classes: rows }: { classes: StatsOut["classes"] }) {
  const classes = rows ?? [];
  if (classes.length === 0) return <EmptyState title="No objects detected" />;
  const data = classes.map((c) => ({ name: c.name, train: c.boxes.train ?? 0, valid: c.boxes.valid ?? 0, test: c.boxes.test ?? 0 }));
  return (
    <div className="class-bars" role="img" aria-label="Boxes per class and split">
      <ResponsiveContainer width="100%" height={Math.max(160, data.length * 36 + 60)} minWidth={300}>
        <BarChart data={data} layout="vertical" margin={{ left: 16, right: 16 }}>
          <XAxis type="number" allowDecimals={false} />
          <YAxis type="category" dataKey="name" width={110} />
          <ChartTooltip />
          <Legend />
          <Bar dataKey="train" name="Train" stackId="a" fill={SPLIT_COLORS.train} isAnimationActive={false} />
          <Bar dataKey="valid" name="Validation" stackId="a" fill={SPLIT_COLORS.valid} isAnimationActive={false} />
          <Bar dataKey="test" name="Test" stackId="a" fill={SPLIT_COLORS.test} isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function StatsView({ stats, onOpenCard }: { stats: StatsOut; onOpenCard: StatusCardProps["onOpen"] }) {
  const timings = Object.entries(stats.timings_s ?? {});
  return (
    <div className="stack-lg">
      {stats.partial && <p className="muted small">The job is still running, so these numbers are partial.</p>}
      <Card title="Images per split">
        <SplitPie split={stats.split} />
        <div className="status-cards">
          <StatusCard kind="duplicated" count={stats.cards.duplicated ?? 0} onOpen={onOpenCard} />
          <StatusCard kind="failed" count={stats.cards.failed ?? 0} reasons={stats.cards.failed_reasons as Record<string, number>} onOpen={onOpenCard} />
          <StatusCard kind="skipped" count={stats.cards.skipped ?? 0} reasons={stats.cards.skipped_reasons as Record<string, number>} onOpen={onOpenCard} />
        </div>
        <p className="muted small">
          {stats.totals?.ok ?? 0} of {stats.totals?.items ?? 0} images kept · {stats.totals?.boxes ?? 0} boxes
        </p>
      </Card>
      <Card title="Objects per class">
        <ClassBars classes={stats.classes} />
      </Card>
      {timings.length > 0 && (
        <Card title="Time per stage">
          <ul className="plan-stages">
            {timings.map(([stage, seconds]) => (
              <li key={stage}>
                <span>{titleCase(stage)}</span>
                <span className="muted">{formatSeconds(seconds)}</span>
              </li>
            ))}
          </ul>
        </Card>
      )}
    </div>
  );
}

export function StatsPanel({ jobId, live, onOpenCard }: { jobId: string | null; live: boolean; onOpenCard: StatusCardProps["onOpen"] }) {
  const stats = useStats(jobId, live);
  if (!jobId) return <EmptyState title="No job selected">Run a job to see statistics.</EmptyState>;
  if (stats.error) return <p className="field-error" role="alert">{stats.error.message}</p>;
  if (!stats.data) return <p className="muted">Loading statistics.</p>;
  return <StatsView stats={stats.data} onOpenCard={onOpenCard} />;
}
