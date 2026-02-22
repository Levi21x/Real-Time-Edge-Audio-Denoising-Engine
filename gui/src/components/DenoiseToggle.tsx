/**
 * DenoiseToggle.tsx
 * -----------------
 * The main AI Noise Reduction toggle switch with a neon-emerald glow
 * effect when active. Built on Radix UI Switch + Tailwind + Framer Motion.
 */

import * as React from "react";
import * as SwitchPrimitive from "@radix-ui/react-switch";
import { motion, AnimatePresence } from "framer-motion";
import { Sparkles, WifiOff } from "lucide-react";
import { cn } from "@/lib/utils";

interface Props {
  checked:   boolean;
  onCheckedChange: (checked: boolean) => void;
  disabled?: boolean;
  label?:    string;
}

export function DenoiseToggle({
  checked,
  onCheckedChange,
  disabled = false,
  label = "AI Noise Reduction",
}: Props) {
  return (
    <div className="no-drag flex items-center justify-between gap-4">
      {/* Label */}
      <div className="flex flex-col gap-0.5">
        <span className="flex items-center gap-1.5 text-sm font-semibold text-foreground">
          <Sparkles
            size={14}
            className={cn(
              "transition-colors duration-300",
              checked ? "text-emerald-400" : "text-muted-foreground"
            )}
          />
          {label}
        </span>
        <span className="text-xs text-muted-foreground">
          {checked ? "Suppressing background noise" : "Pass-through mode"}
        </span>
      </div>

      {/* Switch */}
      <div className="relative">
        {/* Glow effect when active */}
        <AnimatePresence>
          {checked && !disabled && (
            <motion.div
              key="glow"
              className="absolute inset-0 rounded-full"
              initial={{ opacity: 0, scale: 0.8 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.8 }}
              transition={{ duration: 0.3 }}
              style={{
                boxShadow: "0 0 16px 4px rgba(16, 185, 129, 0.5)",
                borderRadius: "9999px",
              }}
            />
          )}
        </AnimatePresence>

        <SwitchPrimitive.Root
          checked={checked}
          onCheckedChange={onCheckedChange}
          disabled={disabled}
          className={cn(
            "peer relative inline-flex h-6 w-11 shrink-0 cursor-pointer items-center",
            "rounded-full border-2 border-transparent",
            "transition-all duration-300 ease-in-out",
            "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2",
            "disabled:cursor-not-allowed disabled:opacity-50",
            checked
              ? "bg-emerald-500 shadow-[0_0_15px_rgba(16,185,129,0.5)]"
              : "bg-secondary"
          )}
        >
          <SwitchPrimitive.Thumb
            className={cn(
              "pointer-events-none block h-5 w-5 rounded-full bg-white",
              "shadow-lg ring-0",
              "transition-transform duration-300 ease-in-out",
              "data-[state=checked]:translate-x-5 data-[state=unchecked]:translate-x-0"
            )}
          />
        </SwitchPrimitive.Root>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Standalone status badge (used in header)
// ---------------------------------------------------------------------------

interface StatusBadgeProps {
  running:   boolean;
  connected: boolean;
}

export function StatusBadge({ running, connected }: StatusBadgeProps) {
  if (!connected) {
    return (
      <span className="flex items-center gap-1 rounded-full bg-red-900/30 px-2 py-0.5 text-xs font-medium text-red-400">
        <WifiOff size={10} />
        Offline
      </span>
    );
  }
  return (
    <span
      className={cn(
        "flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium",
        running
          ? "bg-emerald-900/40 text-emerald-400"
          : "bg-secondary text-muted-foreground"
      )}
    >
      <span
        className={cn(
          "h-1.5 w-1.5 rounded-full",
          running ? "bg-emerald-400 animate-pulse" : "bg-muted-foreground"
        )}
      />
      {running ? "Active" : "Idle"}
    </span>
  );
}
