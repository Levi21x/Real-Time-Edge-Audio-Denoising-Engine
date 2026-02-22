/**
 * App.tsx
 * -------
 * The main UI panel. Frameless, dark, system-tray-docked widget.
 *
 * Layout:
 *  ┌─────────────────────────────────┐
 *  │  [drag] AI Denoiser      [●●●]  │  ← title bar / window controls
 *  ├─────────────────────────────────┤
 *  │  ERROR BANNER (if any)          │
 *  ├─────────────────────────────────┤
 *  │  Mic Input   [select ▾]         │
 *  │  Output      [select ▾]         │
 *  ├─────────────────────────────────┤
 *  │  AI Noise Reduction  [toggle]   │
 *  ├─────────────────────────────────┤
 *  │  ╠════ waveform visualizer ════╣ │
 *  ├─────────────────────────────────┤
 *  │  [Refresh]   [Start] / [Stop]   │
 *  └─────────────────────────────────┘
 */

import { useState, useCallback } from "react";
import { appWindow } from "@tauri-apps/api/window";
import { motion, AnimatePresence } from "framer-motion";
import { Minus, X, AlertCircle, RefreshCw, Zap, ZapOff } from "lucide-react";

import { useAudioEngine } from "@/hooks/useAudioEngine";
import { MicrophoneSelect }    from "@/components/MicrophoneSelect";
import { DenoiseToggle, StatusBadge } from "@/components/DenoiseToggle";
import { WaveformVisualizer }  from "@/components/WaveformVisualizer";
import { cn } from "@/lib/utils";

function App() {
  const engine = useAudioEngine();

  const [inputDevice,  setInputDevice]  = useState<number | null>(null);
  const [outputDevice, setOutputDevice] = useState<number | null>(null);

  // ---------------------------------------------------------------------------
  // Window controls
  // ---------------------------------------------------------------------------
  const handleMinimize = () => appWindow.minimize().catch(() => {});
  const handleClose    = () => appWindow.close().catch(() => {});

  // ---------------------------------------------------------------------------
  // Engine actions
  // ---------------------------------------------------------------------------
  const handleToggle = useCallback((checked: boolean) => {
    if (checked) {
      if (inputDevice === null || outputDevice === null) return;
      engine.startEngine(inputDevice, outputDevice, false);
    } else {
      engine.stopEngine();
    }
  }, [inputDevice, outputDevice, engine]);

  const handleBypassToggle = useCallback(() => {
    engine.setBypass(!engine.bypass);
  }, [engine]);

  const canStart = inputDevice !== null && outputDevice !== null && engine.connected;

  return (
    <div className="relative w-[340px] min-h-screen bg-background text-foreground overflow-hidden rounded-xl border border-border shadow-2xl flex flex-col">

      {/* Subtle top glow when running */}
      <AnimatePresence>
        {engine.running && (
          <motion.div
            key="top-glow"
            className="absolute top-0 left-0 right-0 h-px"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            style={{ background: "linear-gradient(90deg, transparent, #10b981, transparent)" }}
          />
        )}
      </AnimatePresence>

      {/* ------------------------------------------------------------------ */}
      {/* Title bar                                                           */}
      {/* ------------------------------------------------------------------ */}
      <div className="drag-region flex items-center justify-between px-4 pt-4 pb-2">
        <div className="flex items-center gap-2">
          <div className={cn(
            "h-6 w-6 rounded-md flex items-center justify-center",
            "bg-emerald-500/20 border border-emerald-500/30"
          )}>
            <Zap size={12} className="text-emerald-400" />
          </div>
          <span className="text-sm font-semibold tracking-tight">AI Denoiser</span>
          <StatusBadge running={engine.running} connected={engine.connected} />
        </div>

        <div className="no-drag flex items-center gap-1">
          <button
            onClick={handleMinimize}
            className="rounded p-1 text-muted-foreground hover:bg-secondary hover:text-foreground transition-colors"
            title="Minimize"
          >
            <Minus size={12} />
          </button>
          <button
            onClick={handleClose}
            className="rounded p-1 text-muted-foreground hover:bg-red-900/40 hover:text-red-400 transition-colors"
            title="Close"
          >
            <X size={12} />
          </button>
        </div>
      </div>

      {/* ------------------------------------------------------------------ */}
      {/* Connection error banner                                             */}
      {/* ------------------------------------------------------------------ */}
      <AnimatePresence>
        {engine.error && (
          <motion.div
            key="error"
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            className="overflow-hidden"
          >
            <div className="mx-4 mb-2 flex items-start gap-2 rounded-md border border-red-800/50 bg-red-900/20 px-3 py-2 text-xs text-red-400">
              <AlertCircle size={12} className="mt-0.5 shrink-0" />
              <span>{engine.error}</span>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* ------------------------------------------------------------------ */}
      {/* Content                                                             */}
      {/* ------------------------------------------------------------------ */}
      <div className="no-drag flex flex-col gap-4 px-4 pb-4 flex-1">

        {/* Device selection */}
        <div className="flex flex-col gap-3 rounded-lg border border-border bg-card p-3">
          <MicrophoneSelect
            label="Microphone Input"
            mode="input"
            devices={engine.devices}
            value={inputDevice}
            onChange={setInputDevice}
            disabled={engine.running}
          />
          <MicrophoneSelect
            label="Output / Virtual Cable"
            mode="output"
            devices={engine.devices}
            value={outputDevice}
            onChange={setOutputDevice}
            disabled={engine.running}
          />
        </div>

        {/* AI toggle */}
        <div className="rounded-lg border border-border bg-card p-3">
          <DenoiseToggle
            checked={engine.running}
            onCheckedChange={handleToggle}
            disabled={!canStart && !engine.running}
          />
        </div>

        {/* Waveform */}
        <div className="rounded-lg border border-border bg-card p-3">
          <WaveformVisualizer
            inputRms={engine.volume.input}
            outputRms={engine.volume.output}
            running={engine.running}
            width={292}
            height={52}
          />
        </div>

        {/* Controls row */}
        <div className="flex items-center gap-2">
          {/* Refresh devices */}
          <button
            onClick={engine.listDevices}
            className={cn(
              "flex items-center gap-1.5 rounded-md border border-border",
              "bg-secondary px-3 py-1.5 text-xs font-medium text-muted-foreground",
              "hover:border-emerald-500/30 hover:text-foreground transition-colors",
              "disabled:opacity-40 disabled:cursor-not-allowed"
            )}
            title="Refresh device list"
          >
            <RefreshCw size={11} />
            Refresh
          </button>

          {/* Bypass toggle */}
          {engine.running && (
            <button
              onClick={handleBypassToggle}
              className={cn(
                "flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-xs font-medium transition-colors",
                engine.bypass
                  ? "border-amber-500/30 bg-amber-900/20 text-amber-400"
                  : "border-border bg-secondary text-muted-foreground hover:border-emerald-500/30 hover:text-foreground"
              )}
            >
              <ZapOff size={11} />
              {engine.bypass ? "Bypass ON" : "Bypass"}
            </button>
          )}

          {/* Start / Stop */}
          <button
            onClick={() => engine.running ? engine.stopEngine() : handleToggle(true)}
            disabled={!canStart && !engine.running}
            className={cn(
              "ml-auto flex items-center gap-1.5 rounded-md px-4 py-1.5 text-xs font-semibold",
              "transition-all duration-200",
              "disabled:opacity-40 disabled:cursor-not-allowed",
              engine.running
                ? "bg-red-900/40 border border-red-700/40 text-red-400 hover:bg-red-900/60"
                : "bg-emerald-600 text-white hover:bg-emerald-500 shadow-[0_0_12px_rgba(16,185,129,0.3)] hover:shadow-[0_0_16px_rgba(16,185,129,0.5)]"
            )}
          >
            {engine.running
              ? (<><ZapOff size={11} /> Stop</>)
              : (<><Zap size={11} /> Start</>)
            }
          </button>
        </div>
      </div>
    </div>
  );
}

export default App;
