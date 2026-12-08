/** Horizontal stage stepper; each step shows its state in text and, when running, done/total. */
import { Check, CircleAlert, Loader2 } from "lucide-react";

export type StepState = "pending" | "running" | "done" | "failed";

export interface Step {
  id: string;
  label: string;
  state: StepState;
  done?: number;
  total?: number;
}

const STATE_LABEL: Record<StepState, string> = { pending: "Waiting", running: "Running", done: "Done", failed: "Failed" };

export function Stepper({ steps }: { steps: Step[] }) {
  return (
    <ol className="stepper" aria-label="Pipeline stages">
      {steps.map((step) => (
        <li key={step.id} className={`step step-${step.state}`} aria-current={step.state === "running" ? "step" : undefined}>
          <span className="step-mark" aria-hidden>
            {step.state === "done" && <Check size={14} />}
            {step.state === "running" && <Loader2 size={14} className="spin" />}
            {step.state === "failed" && <CircleAlert size={14} />}
          </span>
          <span className="step-label">{step.label}</span>
          <span className="step-state">
            {step.state === "running" && step.total ? `${step.done ?? 0}/${step.total}` : STATE_LABEL[step.state]}
          </span>
        </li>
      ))}
    </ol>
  );
}
