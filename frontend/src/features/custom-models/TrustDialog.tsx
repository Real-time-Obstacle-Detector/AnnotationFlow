/** Red confirmation before the app accepts code: the adapter's hash, its first lines and an explicit tick box. */
import { ShieldAlert } from "lucide-react";
import { useEffect, useState } from "react";

import type { AdapterSummary } from "../../api/types";
import { Button, Dialog } from "../../components/ui";

interface Props {
  open: boolean;
  adapter: AdapterSummary | null | undefined;
  busy?: boolean;
  error?: string | null;
  onCancel: () => void;
  onTrust: (trust: { sha256: string; confirmed: boolean }) => void;
}

export function TrustDialog({ open, adapter, busy, error, onCancel, onTrust }: Props) {
  const [checked, setChecked] = useState(false);
  // A new file or a reopened dialog must be confirmed again.
  useEffect(() => setChecked(false), [open, adapter?.sha256]);
  return (
    <Dialog
      open={open}
      onOpenChange={(next) => !next && onCancel()}
      title="Trust this code?"
      footer={
        <>
          <Button onClick={onCancel}>Cancel</Button>
          <Button variant="danger" disabled={!checked || !adapter} loading={busy} onClick={() => adapter && onTrust({ sha256: adapter.sha256, confirmed: true })}>
            Use this adapter
          </Button>
        </>
      }
    >
      <div className="trust stack">
        <p className="bad">
          <ShieldAlert size={18} aria-hidden /> adapter.py is a program. It runs on your computer with your permissions.
        </p>
        {adapter && (
          <>
            <p className="small">
              sha256 <code>{adapter.sha256}</code>
            </p>
            <pre className="code-block" aria-label="Adapter code">
              {adapter.first_lines.join("\n")}
            </pre>
            {adapter.total_lines > adapter.first_lines.length && (
              <p className="muted small">
                Showing {adapter.first_lines.length} of {adapter.total_lines} lines. Read the whole file before you continue.
              </p>
            )}
          </>
        )}
        <label className="check">
          <input type="checkbox" checked={checked} onChange={(e) => setChecked(e.target.checked)} />I trust this code and understand it runs on my computer
        </label>
        {error && (
          <p className="field-error" role="alert">
            {error}
          </p>
        )}
      </div>
    </Dialog>
  );
}
