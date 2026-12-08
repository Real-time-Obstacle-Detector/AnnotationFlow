/** Run tab: plan, start/cancel/retry, stage stepper and the live log tail. */
import { useQueryClient } from "@tanstack/react-query";
import { Play, RotateCcw, Square, Wifi, WifiOff } from "lucide-react";
import { useEffect } from "react";

import { useCancelJob, useCreateJob, useJob, useRetryJob } from "../../api/hooks";
import type { StreamState } from "../../api/sse";
import { isJobTerminal, PRE_STAGES, STAGES } from "../../api/types";
import { Badge, Button, Card, EmptyState, Progress, Stepper } from "../../components/ui";
import type { Step } from "../../components/ui";
import { formatSeconds, titleCase } from "../../lib/format";
import { buildJobRequest, detectorChosen, preprocessStages, splitSum } from "../../lib/jobRequest";
import { useJobLive } from "../job/useJobLive";
import type { JobLive } from "../job/jobState";
import { useWorkspace } from "../shell/workspace";
import { LiveLogTail } from "./LiveLogTail";
import { PlanSummary } from "./PlanSummary";

export function toSteps(live: JobLive, pre: readonly string[] = []): Step[] {
  const ids: string[] = STAGES.flatMap((id) => (id === "detect" ? [...PRE_STAGES.filter((p) => pre.includes(p)), id] : [id]));
  return ids.map((id) => {
    const stage = live.stages[id];
    return { id, label: titleCase(id), state: stage?.state ?? "pending", done: stage?.done, total: stage?.total };
  });
}

export function ConnectionBadge({ state }: { state: StreamState }) {
  if (state === "open") return <Badge tone="success"><Wifi size={12} aria-hidden /> Live</Badge>;
  if (state === "reconnecting") return <Badge tone="warning"><WifiOff size={12} aria-hidden /> Reconnecting</Badge>;
  if (state === "ended") return <Badge>Finished</Badge>;
  if (state === "connecting") return <Badge>Connecting</Badge>;
  return null;
}

export function RunPanel() {
  const { settings, jobId, openJob, setTab } = useWorkspace();
  const job = useJob(jobId);
  const create = useCreateJob();
  const cancel = useCancelJob();
  const retry = useRetryJob();
  const { live, connection } = useJobLive(jobId);
  const client = useQueryClient();

  // The stream is faster than polling: refresh the job, stats, logs and downloads whenever the status changes.
  useEffect(() => {
    if (jobId && live.status) void client.invalidateQueries({ queryKey: ["jobs", jobId] });
  }, [client, jobId, live.status]);

  const status = live.status ?? job.data?.status ?? null;
  const running = status === "queued" || status === "running";
  const finished = isJobTerminal(status ?? undefined);
  const ratiosOk = splitSum(settings) === 1;
  const canStart = !!settings.importId && ratiosOk && detectorChosen(settings) && !running;
  const current = live.stage ? live.stages[live.stage] : undefined;

  const start = () =>
    create.mutate(buildJobRequest(settings), {
      onSuccess: (created) => openJob(created.job_id),
    });

  return (
    <div className="stack-lg">
      <PlanSummary />
      <Card
        title="Run"
        aria-label="Run"
        action={<ConnectionBadge state={connection} />}
      >
        <div className="controls">
          <Button variant="primary" icon={<Play size={16} aria-hidden />} onClick={start} loading={create.isPending} disabled={!canStart}>
            Start
          </Button>
          <Button icon={<Square size={16} aria-hidden />} onClick={() => jobId && cancel.mutate(jobId)} disabled={!running} loading={cancel.isPending}>
            Cancel
          </Button>
          <Button
            icon={<RotateCcw size={16} aria-hidden />}
            disabled={!finished || status === "completed"}
            loading={retry.isPending}
            onClick={() =>
              jobId &&
              retry.mutate({ id: jobId, apiKey: settings.roboflow.apiKey || undefined }, { onSuccess: (created) => openJob(created.job_id) })
            }
          >
            Retry
          </Button>
          {status === "completed" && (
            <Button onClick={() => setTab("results")}>See results</Button>
          )}
        </div>
        {[create.error, cancel.error, retry.error].map(
          (error, index) =>
            error && (
              <p key={index} className="field-error" role="alert">
                {error.message}
              </p>
            ),
        )}
        {!jobId ? (
          <EmptyState title="No job yet">Press Start to run the pipeline on the selected import.</EmptyState>
        ) : (
          <>
            <p className="muted small" aria-live="polite">
              Status: <strong>{status ?? "loading"}</strong>
              {live.errorCode && ` (${live.errorCode})`}
              {running && live.etaS ? ` · about ${formatSeconds(live.etaS)} left` : ""}
            </p>
            <Stepper steps={toSteps(live, preprocessStages(settings).map((s) => s.name))} />
            {current && current.total > 0 && running && <Progress value={current.done} max={current.total} label="Stage progress" />}
            <LiveLogTail logs={live.logs} dropped={live.dropped} />
          </>
        )}
      </Card>
    </div>
  );
}
