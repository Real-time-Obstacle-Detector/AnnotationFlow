/** Fixed-row-height virtual list: only the rows near the viewport are in the DOM. */
import { useState } from "react";
import type { ReactNode } from "react";

interface Props<T> {
  items: T[];
  rowHeight: number;
  height: number;
  overscan?: number;
  label: string;
  render: (item: T, index: number) => ReactNode;
}

export function VirtualList<T>({ items, rowHeight, height, overscan = 8, label, render }: Props<T>) {
  const [scrollTop, setScrollTop] = useState(0);
  const first = Math.max(0, Math.floor(scrollTop / rowHeight) - overscan);
  const last = Math.min(items.length, Math.ceil((scrollTop + height) / rowHeight) + overscan);
  return (
    <div
      className="vlist"
      style={{ height }}
      role="log"
      aria-label={label}
      tabIndex={0}
      onScroll={(e) => setScrollTop(e.currentTarget.scrollTop)}
    >
      <ul style={{ height: items.length * rowHeight, position: "relative", margin: 0, padding: 0 }}>
        {items.slice(first, last).map((item, offset) => (
          <li key={first + offset} className="vrow" style={{ position: "absolute", top: (first + offset) * rowHeight, height: rowHeight, left: 0, right: 0 }}>
            {render(item, first + offset)}
          </li>
        ))}
      </ul>
    </div>
  );
}
