/** Small status label; always carries text, never colour alone. */
import type { ReactNode } from "react";

export type Tone = "neutral" | "accent" | "success" | "warning" | "error" | "info";

export function Badge({ tone = "neutral", children }: { tone?: Tone; children: ReactNode }) {
  return <span className={`badge badge-${tone}`}>{children}</span>;
}
