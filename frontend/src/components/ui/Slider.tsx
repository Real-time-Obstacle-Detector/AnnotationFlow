/** Radix slider with a label and a live value; arrow keys move by `step`. */
import * as RadixSlider from "@radix-ui/react-slider";
import { useId } from "react";

interface Props {
  label: string;
  value: number;
  onValueChange: (value: number) => void;
  min?: number;
  max?: number;
  step?: number;
  format?: (value: number) => string;
}

export function Slider({ label, value, onValueChange, min = 0, max = 1, step = 0.05, format = (v) => String(v) }: Props) {
  const id = useId();
  return (
    <div className="slider">
      <div className="slider-head">
        <label id={id}>{label}</label>
        <output aria-live="off">{format(value)}</output>
      </div>
      <RadixSlider.Root
        className="slider-root"
        value={[value]}
        min={min}
        max={max}
        step={step}
        onValueChange={([v]) => v !== undefined && onValueChange(v)}
      >
        <RadixSlider.Track className="slider-track">
          <RadixSlider.Range className="slider-range" />
        </RadixSlider.Track>
        <RadixSlider.Thumb className="slider-thumb" aria-labelledby={id} />
      </RadixSlider.Root>
    </div>
  );
}
