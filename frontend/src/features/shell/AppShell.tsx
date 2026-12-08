/** Layout: top bar, sidebar and the three main tabs (Import, Run, Results). */
import { Play, ScrollText, Upload } from "lucide-react";

import { Tabs } from "../../components/ui";
import { ImportsPanel } from "../imports/ImportsPanel";
import { RunPanel } from "../run/RunPanel";
import { ResultsPanel } from "../stats/ResultsPanel";
import { Sidebar } from "./Sidebar";
import { TopBar } from "./TopBar";
import { useWorkspace } from "./workspace";
import type { MainTab } from "./workspace";

export function AppShell() {
  const { tab, setTab } = useWorkspace();
  return (
    <div className="shell">
      <TopBar />
      <Sidebar />
      <main className="main">
        <Tabs
          value={tab}
          onValueChange={(value) => setTab(value as MainTab)}
          items={[
            { value: "import", label: "Import", icon: <Upload size={16} aria-hidden />, content: <ImportsPanel /> },
            { value: "run", label: "Run", icon: <Play size={16} aria-hidden />, content: <RunPanel /> },
            { value: "results", label: "Results", icon: <ScrollText size={16} aria-hidden />, content: <ResultsPanel /> },
          ]}
        />
      </main>
    </div>
  );
}
