import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";

import { Button, Dialog, Slider, Stepper } from "./index";

function DialogDemo() {
  const [open, setOpen] = useState(false);
  return (
    <>
      <Button onClick={() => setOpen(true)}>Open report</Button>
      <Dialog open={open} onOpenChange={setOpen} title="Import report" description="Details">
        <input aria-label="First" />
        <button type="button">Second</button>
      </Dialog>
    </>
  );
}

describe("Dialog", () => {
  it("moves focus inside, traps Tab and returns focus to the trigger on Escape", async () => {
    const user = userEvent.setup();
    render(<DialogDemo />);
    const trigger = screen.getByRole("button", { name: "Open report" });
    await user.click(trigger);
    const dialog = await screen.findByRole("dialog", { name: "Import report" });
    expect(dialog.contains(document.activeElement)).toBe(true);
    for (let i = 0; i < 6; i += 1) {
      await user.tab();
      expect(dialog.contains(document.activeElement)).toBe(true);
    }
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).toBeNull();
    await waitFor(() => expect(trigger).toHaveFocus());
  });
});

describe("Slider", () => {
  it("changes by one step per arrow key and jumps with Home and End", async () => {
    const user = userEvent.setup();
    const seen: number[] = [];
    function Demo() {
      const [value, setValue] = useState(0.5);
      return (
        <Slider
          label="Confidence"
          value={value}
          step={0.1}
          onValueChange={(v) => {
            seen.push(Math.round(v * 100) / 100);
            setValue(v);
          }}
        />
      );
    }
    render(<Demo />);
    const thumb = screen.getByRole("slider", { name: "Confidence" });
    thumb.focus();
    await user.keyboard("{ArrowRight}");
    await user.keyboard("{ArrowLeft}{ArrowLeft}");
    await user.keyboard("{End}");
    await user.keyboard("{Home}");
    expect(seen).toEqual([0.6, 0.5, 0.4, 1, 0]);
  });
});

describe("Stepper", () => {
  it("shows done/total for the running step and text for the others", () => {
    render(
      <Stepper
        steps={[
          { id: "a", label: "Import", state: "done" },
          { id: "b", label: "Detect", state: "running", done: 3, total: 10 },
          { id: "c", label: "Export", state: "pending" },
        ]}
      />,
    );
    expect(screen.getByText("3/10")).toBeInTheDocument();
    expect(screen.getByText("Done")).toBeInTheDocument();
    expect(screen.getByText("Waiting")).toBeInTheDocument();
    expect(screen.getByText("Detect").closest("li")).toHaveAttribute("aria-current", "step");
  });
});
