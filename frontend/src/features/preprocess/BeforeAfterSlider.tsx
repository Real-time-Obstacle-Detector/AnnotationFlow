/** Before/after comparison: two stacked images with a draggable divider (pointer and arrow keys) and a stats line. */
import { useRef, useState } from "react";
import type { KeyboardEvent, PointerEvent, ReactNode } from "react";

import { API_BASE } from "../../api/client";

interface Props {
  beforeUrl: string;
  afterUrl: string;
  /** Optional third image (for example the privacy overlay) shown through a toggle. */
  overlayUrl?: string | null;
  stats?: ReactNode;
}

const src = (url: string) => (url.startsWith("/") ? `${API_BASE}${url}` : url);

export function BeforeAfterSlider({ beforeUrl, afterUrl, overlayUrl, stats }: Props) {
  const [position, setPosition] = useState(50);
  const [overlay, setOverlay] = useState(false);
  const frame = useRef<HTMLDivElement>(null);

  const move = (clientX: number) => {
    const box = frame.current?.getBoundingClientRect();
    if (!box || box.width === 0) return;
    setPosition(Math.min(100, Math.max(0, ((clientX - box.left) / box.width) * 100)));
  };
  const onPointerDown = (event: PointerEvent<HTMLDivElement>) => {
    event.currentTarget.setPointerCapture?.(event.pointerId);
    move(event.clientX);
  };
  const onPointerMove = (event: PointerEvent<HTMLDivElement>) => {
    if (event.buttons) move(event.clientX);
  };
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const step = event.shiftKey ? 10 : 2;
    if (event.key === "ArrowLeft") setPosition((p) => Math.max(0, p - step));
    else if (event.key === "ArrowRight") setPosition((p) => Math.min(100, p + step));
    else if (event.key === "Home") setPosition(0);
    else if (event.key === "End") setPosition(100);
    else return;
    event.preventDefault();
  };

  return (
    <figure className="ba">
      <div ref={frame} className="ba-frame" onPointerDown={onPointerDown} onPointerMove={onPointerMove}>
        <img className="ba-img" src={src(overlay && overlayUrl ? overlayUrl : afterUrl)} alt="After" draggable={false} />
        <div className="ba-before" style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}>
          <img className="ba-img" src={src(beforeUrl)} alt="Before" draggable={false} />
        </div>
        <div
          className="ba-handle"
          role="slider"
          tabIndex={0}
          aria-label="Before and after divider"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(position)}
          style={{ left: `${position}%` }}
          onKeyDown={onKeyDown}
        />
        <span className="ba-tag ba-tag-left">Before</span>
        <span className="ba-tag ba-tag-right">{overlay ? "Detections" : "After"}</span>
      </div>
      <figcaption className="ba-caption">
        {overlayUrl && (
          <label className="check">
            <input type="checkbox" checked={overlay} onChange={(e) => setOverlay(e.target.checked)} />
            Show detected boxes
          </label>
        )}
        {stats && <div className="ba-stats">{stats}</div>}
      </figcaption>
    </figure>
  );
}
