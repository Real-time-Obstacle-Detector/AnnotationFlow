/** Determinate progress bar (Radix). */
import * as RadixProgress from "@radix-ui/react-progress";

interface Props {
  value: number;
  max?: number;
  label: string;
}

export function Progress({ value, max = 100, label }: Props) {
  const pct = max > 0 ? Math.min(100, Math.max(0, (value / max) * 100)) : 0;
  return (
    <RadixProgress.Root className="progress" value={value} max={max} aria-label={label}>
      <RadixProgress.Indicator className="progress-bar" style={{ width: `${pct}%` }} />
    </RadixProgress.Root>
  );
}
