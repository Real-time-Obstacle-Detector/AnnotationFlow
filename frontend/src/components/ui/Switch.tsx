/** Radix switch with an inline label. */
import * as RadixSwitch from "@radix-ui/react-switch";
import { useId } from "react";

interface Props {
  checked: boolean;
  onCheckedChange: (value: boolean) => void;
  label: string;
  disabled?: boolean;
}

export function Switch({ checked, onCheckedChange, label, disabled }: Props) {
  const id = useId();
  return (
    <div className="switch-row">
      <RadixSwitch.Root id={id} className="switch" checked={checked} onCheckedChange={onCheckedChange} disabled={disabled}>
        <RadixSwitch.Thumb className="switch-thumb" />
      </RadixSwitch.Root>
      <label htmlFor={id}>{label}</label>
    </div>
  );
}
