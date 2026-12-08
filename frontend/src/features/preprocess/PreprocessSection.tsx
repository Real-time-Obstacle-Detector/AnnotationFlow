/** Sidebar section "Pre-processing": four collapsible panels (privacy, enhance, compress, augment). */
import { ChevronDown, ChevronRight } from "lucide-react";
import { useState } from "react";
import type { ReactNode } from "react";

import { Badge } from "../../components/ui";
import { useWorkspace } from "../shell/workspace";
import { AugmentCard } from "./AugmentCard";
import { CompressCard } from "./CompressCard";
import { EnhanceCard } from "./EnhanceCard";
import { PrivacyCard } from "./PrivacyCard";

function Panel({ id, title, on, children }: { id: string; title: string; on: boolean; children: ReactNode }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="pre-panel">
      <button type="button" className="pre-head" aria-expanded={open} aria-controls={`pre-${id}`} onClick={() => setOpen(!open)}>
        {open ? <ChevronDown size={16} aria-hidden /> : <ChevronRight size={16} aria-hidden />}
        <span>{title}</span>
        {on && <Badge tone="accent">On</Badge>}
      </button>
      {open && (
        <div id={`pre-${id}`} className="pre-body">
          {children}
        </div>
      )}
    </div>
  );
}

export function PreprocessSection() {
  const { privacy, enhance, compress, augment } = useWorkspace().settings.preprocess;
  return (
    <section className="side-section" aria-labelledby="pre-h">
      <h2 id="pre-h" className="side-title">
        Pre-processing
      </h2>
      <Panel id="privacy" title="Privacy" on={privacy.enabled}>
        <PrivacyCard />
      </Panel>
      <Panel id="enhance" title="Enhance" on={enhance.enabled}>
        <EnhanceCard />
      </Panel>
      <Panel id="compress" title="Compress" on={compress.enabled}>
        <CompressCard />
      </Panel>
      <Panel id="augment" title="Augment" on={augment.enabled}>
        <AugmentCard />
      </Panel>
    </section>
  );
}
