/** A "Preview" button plus the before/after result for one image; shared by the four cards. */
import { Eye, TriangleAlert } from "lucide-react";
import type { ReactNode } from "react";

import { Button } from "../../components/ui";
import type { ApiError } from "../../api/client";
import { BeforeAfterSlider } from "./BeforeAfterSlider";
import type { SampleImage } from "./useSampleImage";

interface PreviewResult {
  before_url: string;
  after_url: string;
  overlay_url?: string | null;
}

interface Props<T extends PreviewResult> {
  sample: SampleImage | null;
  pending: boolean;
  data: T | undefined;
  error: ApiError | Error | null;
  onPreview: (sample: SampleImage) => void;
  stats: (data: T) => ReactNode;
  disabled?: boolean;
  label?: string;
}

export function PreviewBlock<T extends PreviewResult>({ sample, pending, data, error, onPreview, stats, disabled, label = "Preview" }: Props<T>) {
  return (
    <div className="preview-block">
      <Button
        icon={<Eye size={16} aria-hidden />}
        loading={pending}
        disabled={!sample || disabled}
        onClick={() => sample && onPreview(sample)}
      >
        {label}
      </Button>
      {!sample && <p className="muted small">Select an import to preview on its first image.</p>}
      <div aria-live="polite">
        {error && (
          <p className="bad small">
            <TriangleAlert size={14} aria-hidden /> {error.message}
          </p>
        )}
      </div>
      {data && <BeforeAfterSlider beforeUrl={data.before_url} afterUrl={data.after_url} overlayUrl={data.overlay_url} stats={stats(data)} />}
    </div>
  );
}

export const kb = (bytes: number) => (bytes >= 1048576 ? `${(bytes / 1048576).toFixed(2)} MB` : `${(bytes / 1024).toFixed(1)} KB`);
export const db = (value: number | null | undefined) => (value == null ? "n/a" : `${value.toFixed(1)} dB`);
