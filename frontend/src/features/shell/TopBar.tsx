/** Top bar: brand, current job and its status. */
import { Badge } from "../../components/ui";
import type { Tone } from "../../components/ui";
import { AnnotationFlowMark } from "../../assets/logos";
import { useJob } from "../../api/hooks";
import { DownloadsMenu } from "../catalog/DownloadsMenu";
import { ThemeToggle } from "./ThemeToggle";
import { useWorkspace } from "./workspace";

const TONE: Record<string, Tone> = { queued: "neutral", running: "accent", completed: "success", failed: "error", cancelled: "warning" };

export function TopBar() {
  const { jobId } = useWorkspace();
  const job = useJob(jobId);
  return (
    <header className="topbar">
      <div className="brand">
        <AnnotationFlowMark height={28} />
        <span className="brand-name">
          Annotation<span className="brand-accent">Flow</span>
        </span>
      </div>
      <div className="topbar-job">
        {jobId && (
          <div className="topbar-job" aria-label="Current job">
            <code>{jobId}</code>
            {job.data && <Badge tone={TONE[job.data.status] ?? "neutral"}>{job.data.status}</Badge>}
          </div>
        )}
        <DownloadsMenu />
        <ThemeToggle />
      </div>
    </header>
  );
}
