/** Top bar button with the number of running downloads; opens their progress. */
import { Download } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { isActive, useDownloads, useRefreshCatalog } from "../../api/catalogHooks";
import { Button, Dialog } from "../../components/ui";
import { DownloadProgress } from "./DownloadProgress";

export function DownloadsMenu() {
  const downloads = useDownloads();
  const refresh = useRefreshCatalog();
  const [open, setOpen] = useState(false);
  const items = downloads.data?.items.filter((d) => d.status !== "cancelled") ?? [];
  const running = items.filter((d) => isActive(d.status)).length;
  const previous = useRef(running);

  // A download that ended changes the catalog and the installed models.
  useEffect(() => {
    if (running < previous.current) refresh();
    previous.current = running;
  }, [running]);

  if (items.length === 0) return null;
  return (
    <>
      <Button size="sm" icon={<Download size={14} aria-hidden />} onClick={() => setOpen(true)}>
        Downloads{running ? ` (${running})` : ""}
      </Button>
      <Dialog open={open} onOpenChange={setOpen} title="Downloads">
        <ul className="output-list">
          {items.map((download) => (
            <li key={download.id} aria-label={download.name}>
              <strong>{download.name}</strong>
              <DownloadProgress download={download} />
            </li>
          ))}
        </ul>
      </Dialog>
    </>
  );
}
