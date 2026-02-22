/**
 * MicrophoneSelect.tsx
 * --------------------
 * Animated dropdown built with Radix UI Select + Tailwind CSS.
 * Displays all available audio devices, filtered by type (input/output).
 */

import * as React from "react";
import * as SelectPrimitive from "@radix-ui/react-select";
import { ChevronDown, Mic, Speaker } from "lucide-react";
import { AudioDevice } from "@/hooks/useAudioEngine";
import { cn } from "@/lib/utils";

interface Props {
  label:     string;
  mode:      "input" | "output";
  devices:   AudioDevice[];
  value:     number | null;
  onChange:  (deviceIndex: number) => void;
  disabled?: boolean;
}

export function MicrophoneSelect({ label, mode, devices, value, onChange, disabled }: Props) {
  const filtered = devices.filter((d) =>
    mode === "input" ? d.max_input_channels > 0 : d.max_output_channels > 0
  );

  const Icon = mode === "input" ? Mic : Speaker;

  return (
    <div className="flex flex-col gap-1.5">
      <label className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground uppercase tracking-wider">
        <Icon size={12} />
        {label}
      </label>

      <SelectPrimitive.Root
        value={value !== null ? String(value) : ""}
        onValueChange={(v) => onChange(parseInt(v, 10))}
        disabled={disabled}
      >
        <SelectPrimitive.Trigger
          className={cn(
            "no-drag flex h-9 w-full items-center justify-between",
            "rounded-md border border-border bg-secondary px-3 py-2",
            "text-sm ring-offset-background",
            "placeholder:text-muted-foreground",
            "focus:outline-none focus:ring-2 focus:ring-ring focus:ring-offset-1",
            "disabled:cursor-not-allowed disabled:opacity-50",
            "transition-colors duration-150 hover:border-emerald-500/50",
            value !== null && "border-emerald-500/30"
          )}
        >
          <SelectPrimitive.Value placeholder="Select device…" />
          <SelectPrimitive.Icon asChild>
            <ChevronDown size={14} className="text-muted-foreground" />
          </SelectPrimitive.Icon>
        </SelectPrimitive.Trigger>

        <SelectPrimitive.Portal>
          <SelectPrimitive.Content
            className={cn(
              "relative z-50 min-w-[8rem] overflow-hidden",
              "rounded-md border border-border bg-card text-card-foreground shadow-lg",
              "data-[state=open]:animate-in data-[state=closed]:animate-out",
              "data-[state=closed]:fade-out-0 data-[state=open]:fade-in-0",
              "data-[state=closed]:zoom-out-95 data-[state=open]:zoom-in-95",
              "data-[side=bottom]:slide-in-from-top-2"
            )}
            position="popper"
            sideOffset={4}
          >
            <SelectPrimitive.Viewport className="p-1">
              {filtered.length === 0 ? (
                <div className="px-2 py-1.5 text-xs text-muted-foreground">
                  No devices found
                </div>
              ) : (
                filtered.map((d) => (
                  <SelectPrimitive.Item
                    key={d.index}
                    value={String(d.index)}
                    className={cn(
                      "relative flex w-full cursor-default select-none items-center",
                      "rounded-sm px-2 py-1.5 text-sm outline-none",
                      "focus:bg-accent focus:text-accent-foreground",
                      "data-[disabled]:pointer-events-none data-[disabled]:opacity-50",
                      "transition-colors"
                    )}
                  >
                    <SelectPrimitive.ItemText>
                      <span className="truncate max-w-[260px] block">{d.name}</span>
                    </SelectPrimitive.ItemText>
                  </SelectPrimitive.Item>
                ))
              )}
            </SelectPrimitive.Viewport>
          </SelectPrimitive.Content>
        </SelectPrimitive.Portal>
      </SelectPrimitive.Root>
    </div>
  );
}
