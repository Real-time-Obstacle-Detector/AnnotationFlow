import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import type { StatsOut } from "../../api/types";
import { CARD_QUERY } from "./ResultsPanel";
import { StatsView } from "./StatsPanel";

const stats: StatsOut = {
  job_id: "job_1",
  status: "completed",
  partial: false,
  split: { train: 70, valid: 20, test: 10, not_annotated: 3, pending: 0 },
  cards: { duplicated: 4, failed: 2, skipped: 3, skipped_reasons: { no_detections: 3 }, failed_reasons: { invalid_image: 2 } },
  classes: [{ name: "person", boxes: { train: 50, valid: 10, test: 5 }, images: 40 }],
  sources: {},
  privacy: null,
  compression: null,
  timings_s: { detect: 12.4 },
  totals: { items: 112, ok: 100, boxes: 65 },
};

describe("StatsView", () => {
  it("draws the split pie first and the three status cards after it", () => {
    render(<StatsView stats={stats} onOpenCard={() => undefined} />);
    const pie = screen.getByRole("figure", { name: "Images per split" });
    const cards = screen.getAllByRole("button", { name: /Show these log lines/ });
    expect(cards.map((c) => c.textContent)).toEqual([
      expect.stringContaining("Duplicated"),
      expect.stringContaining("Failed"),
      expect.stringContaining("Skipped"),
    ]);
    for (const card of cards) {
      expect(pie.compareDocumentPosition(card) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    }
    expect(within(pie).getByText(/Train:/)).toHaveTextContent("Train: 70 (68%)");
  });

  it("opens the matching log filter when a card is clicked", async () => {
    const opened: string[] = [];
    render(<StatsView stats={stats} onOpenCard={(kind) => opened.push(CARD_QUERY[kind])} />);
    await userEvent.click(screen.getByRole("button", { name: /^Failed/ }));
    await userEvent.click(screen.getByRole("button", { name: /^Duplicated/ }));
    expect(opened).toEqual(["level:error", "level:warning duplicate"]);
  });

  it("states that numbers are partial while the job runs", () => {
    render(<StatsView stats={{ ...stats, partial: true }} onOpenCard={() => undefined} />);
    expect(screen.getByText(/still running/)).toBeInTheDocument();
  });
});
