/** Results tab: statistics, logs and downloads for the open job. */
import { useState } from "react";

import { useJob } from "../../api/hooks";
import { isJobTerminal } from "../../api/types";
import { Tabs } from "../../components/ui";
import { LogsPanel } from "../logs/LogsPanel";
import { OutputsPanel } from "../run/OutputsPanel";
import { useWorkspace } from "../shell/workspace";
import { StatsPanel } from "./StatsPanel";
import type { StatusCardProps } from "./StatsPanel";

/** Search text each status card opens the log view with. */
export const CARD_QUERY: Record<StatusCardProps["kind"], string> = {
  duplicated: "level:warning duplicate",
  failed: "level:error",
  skipped: "level:warning skipped,",
};

export function ResultsPanel() {
  const { jobId } = useWorkspace();
  const job = useJob(jobId);
  const [section, setSection] = useState("stats");
  const [query, setQuery] = useState("");
  const status = job.data?.status;
  const live = !!jobId && !isJobTerminal(status);

  return (
    <Tabs
      value={section}
      onValueChange={setSection}
      items={[
        {
          value: "stats",
          label: "Statistics",
          content: (
            <StatsPanel
              jobId={jobId}
              live={live}
              onOpenCard={(kind) => {
                setQuery(CARD_QUERY[kind]);
                setSection("logs");
              }}
            />
          ),
        },
        { value: "logs", label: "Logs", content: <LogsPanel jobId={jobId} query={query} onQueryChange={setQuery} live={live} /> },
        { value: "downloads", label: "Downloads", content: <OutputsPanel jobId={jobId} completed={status === "completed"} /> },
      ]}
    />
  );
}
