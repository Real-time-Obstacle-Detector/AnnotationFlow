/** Shows the dry-run plan for the current settings: image counts, time, warnings. */
import { ArrowRight, TriangleAlert } from "lucide-react";
import { useEffect } from "react";

import { usePlan } from "../../api/hooks";
import { Card, EmptyState } from "../../components/ui";
import { formatSeconds } from "../../lib/format";
import { buildJobRequest, detectorChosen, splitSum } from "../../lib/jobRequest";
import { useWorkspace } from "../shell/workspace";

export function PlanSummary() {
  const { settings } = useWorkspace();
  const plan = usePlan();
  const { mutate } = plan;
  const request = JSON.stringify(buildJobRequest({ ...settings, roboflow: { ...settings.roboflow, apiKey: "" } }));
  const ratiosOk = splitSum(settings) === 1;

  const chosen = detectorChosen(settings);

  useEffect(() => {
    if (!settings.importId || !ratiosOk || !chosen) return;
    const timer = setTimeout(() => mutate(JSON.parse(request)), 250);
    return () => clearTimeout(timer);
  }, [settings.importId, request, ratiosOk, chosen, mutate]);

  if (!settings.importId) {
    return (
      <Card title="Plan">
        <EmptyState title="Choose an import first">Pick one on the Import tab; the plan appears here.</EmptyState>
      </Card>
    );
  }
  const data = plan.data;
  return (
    <Card title="Plan" aria-label="Plan">
      {!ratiosOk && (
        <p className="field-error" role="alert">
          The split ratios must add up to 100%.
        </p>
      )}
      {!chosen && <p className="warn">Pick one of your models in the sidebar to plan the run.</p>}
      {plan.error && (
        <p className="field-error" role="alert">
          {plan.error.message}
        </p>
      )}
      {data && (
        <>
          <p className="plan-line">
            <strong>{data.images_in}</strong> images in <ArrowRight size={14} aria-hidden /> <strong>{data.images_out}</strong> out
            <span className="muted"> · about {formatSeconds(data.est_seconds)}</span>
          </p>
          <ul className="plan-stages">
            {data.stages.map((stage) => (
              <li key={stage.name}>
                <span>{stage.name}</span>
                <span className="muted">
                  {stage.items_in} to {stage.items_out}
                </span>
              </li>
            ))}
          </ul>
          {data.warnings?.map((warning) => (
            <p key={warning.code} className="warn">
              <TriangleAlert size={14} aria-hidden /> {warning.message}
            </p>
          ))}
        </>
      )}
    </Card>
  );
}
