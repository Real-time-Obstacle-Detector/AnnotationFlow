/** Asks for a hub token for one download (D18). The value lives only in this component and is cleared on use. */
import { KeyRound } from "lucide-react";
import { useEffect, useState } from "react";

import { Button, Dialog, Field } from "../../components/ui";
import { BrandLogo, PLATFORM_LABEL } from "./shared";

export const TOKEN_PROMISE =
  "Your token is used once to download this model and is then discarded. AnnotationFlow never saves, logs or shares it. If the download is paused or the app restarts, you will be asked again.";
const HELP: Record<string, string> = { huggingface: "https://huggingface.co/settings/tokens", kaggle: "https://www.kaggle.com/settings" };

export function TokenDialog({ provider, onCancel, onSubmit }: { provider: string | null; onCancel: () => void; onSubmit: (token: string) => void }) {
  const [token, setToken] = useState("");
  useEffect(() => setToken(""), [provider]);
  return (
    <Dialog open={!!provider} onOpenChange={(open) => !open && onCancel()} title={`${PLATFORM_LABEL[provider ?? ""] ?? "Hub"} token`}>
      <form
        className="stack"
        onSubmit={(event) => {
          event.preventDefault();
          const value = token.trim();
          setToken("");
          if (value) onSubmit(value);
        }}
      >
        <BrandLogo id={provider ?? ""} height={28} />
        <Field label="Access token" hint="Read access is enough.">
          {(props) => <input {...props} type="password" autoComplete="off" value={token} onChange={(e) => setToken(e.target.value)} />}
        </Field>
        {provider && HELP[provider] && (
          <a href={HELP[provider]} target="_blank" rel="noreferrer" className="small">
            Where to create a token
          </a>
        )}
        <p className="small">{TOKEN_PROMISE}</p>
        <footer className="dialog-foot">
          <Button onClick={onCancel}>Cancel</Button>
          <Button type="submit" variant="primary" disabled={!token.trim()} icon={<KeyRound size={16} aria-hidden />}>
            Use once and download
          </Button>
        </footer>
      </form>
    </Dialog>
  );
}
