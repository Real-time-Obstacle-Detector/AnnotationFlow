/** Flat card with an optional heading and right-hand action. */
import type { ReactNode } from "react";

interface CardProps {
  title?: ReactNode;
  action?: ReactNode;
  children: ReactNode;
  className?: string;
  as?: "section" | "div";
  "aria-label"?: string;
}

export function Card({ title, action, children, className, as: Tag = "section", ...rest }: CardProps) {
  return (
    <Tag className={`card ${className ?? ""}`} {...rest}>
      {(title || action) && (
        <header className="card-head">
          {title && <h3 className="card-title">{title}</h3>}
          {action && <div className="card-action">{action}</div>}
        </header>
      )}
      {children}
    </Tag>
  );
}
