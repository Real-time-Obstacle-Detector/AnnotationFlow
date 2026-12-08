/** Confirmation shown every time bytes will be fetched: size, source, destination and the licence tick box. */
import { Download } from "lucide-react";
import { useState } from "react";

import { startDownload, useRefreshCatalog } from "../../api/catalogHooks";
import type { CatalogCard } from "../../api/types";
import { Button, Dialog } from "../../components/ui";
import { formatBytes } from "../../lib/format";
import { LicenseBadge, PLATFORM_LABEL } from "./shared";
import { TokenDialog } from "./TokenDialog";

export function DownloadConfirmDialog({ card, onClose }: { card: CatalogCard; onClose: () => void }) {
  const refresh = useRefreshCatalog();
  const [accepted, setAccepted] = useState(!!card.license_accepted_at);
  const [askToken, setAskToken] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const partial = card.state === "partial" ? card.progress : null;
  const from = PLATFORM_LABEL[card.platform] ?? card.platform;

  const start = async (token?: string) => {
    setBusy(true);
    setError(null);
    try {
      await startDownload({ catalog_id: card.id, accept_license: accepted, ...(token ? { token } : {}) });
      refresh();
      onClose();
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : "Could not start the download.");
    } finally {
      setBusy(false);
      setAskToken(false);
    }
  };

  return (
    <>
      <Dialog
        open={!askToken}
        onOpenChange={(open) => !open && !askToken && onClose()}
        title={partial ? "Resume download" : "Download model"}
        footer={
          <>
            <Button onClick={onClose}>Cancel</Button>
            <Button
              variant="primary"
              icon={<Download size={16} aria-hidden />}
              disabled={!accepted}
              loading={busy}
              onClick={() => (card.requires_token ? setAskToken(true) : void start())}
            >
              {partial ? "Resume" : "Download"}
            </Button>
          </>
        }
      >
        <div className="stack">
          <p>
            {partial
              ? `Resume the download of ${card.name}: ${formatBytes(partial.bytes_done)} of ${formatBytes(partial.bytes_total)} already in the cache.`
              : `Download ${card.name} (${formatBytes(card.size_bytes)}) from ${from} into the app's model folder?`}
          </p>
          <p className="inline">
            <LicenseBadge license={card.license} />
            <a href={card.license.url} target="_blank" rel="noreferrer" className="small">
              Read the licence
            </a>
          </p>
          {card.license.note && <p className="warn">{card.license.note}</p>}
          <label className="check">
            <input type="checkbox" checked={accepted} onChange={(e) => setAccepted(e.target.checked)} />I accept the {card.license.spdx} licence
          </label>
          {error && (
            <p className="field-error" role="alert">
              {error}
            </p>
          )}
        </div>
      </Dialog>
      <TokenDialog provider={askToken ? (card.requires_token ?? null) : null} onCancel={() => setAskToken(false)} onSubmit={(token) => void start(token)} />
    </>
  );
}
