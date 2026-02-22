/**
 * WaveformVisualizer.tsx
 * ----------------------
 * 60 fps canvas-based audio waveform visualizer.
 * Draws a smooth bar graph that scales to the real-time RMS volume
 * received from the backend.
 *
 * Uses requestAnimationFrame + HTML5 Canvas — no external dependencies.
 */

import { useEffect, useRef } from "react";

interface Props {
  inputRms:  number;   // 0–1 input level
  outputRms: number;   // 0–1 output level
  running:   boolean;
  width?:    number;
  height?:   number;
}

const BAR_COUNT   = 48;
const BAR_GAP     = 2;
const DECAY_RATE  = 0.92;   // amplitude decay per frame
const RISE_RATE   = 0.60;   // amplitude rise response

// Emerald colour for active bars
const COLOR_INPUT  = "rgba(16,185,129,0.85)";   // emerald-500
const COLOR_OUTPUT = "rgba(52,211,153,0.55)";   // emerald-400 (lighter)
const COLOR_IDLE   = "rgba(55,65,81,0.6)";       // gray-700

export function WaveformVisualizer({ inputRms, outputRms, running, width = 320, height = 56 }: Props) {
  const canvasRef   = useRef<HTMLCanvasElement>(null);
  const barsRef     = useRef<Float32Array>(new Float32Array(BAR_COUNT).fill(0));
  const frameRef    = useRef<number>(0);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d")!;

    const barWidth = (width - BAR_GAP * (BAR_COUNT - 1)) / BAR_COUNT;

    const render = () => {
      ctx.clearRect(0, 0, width, height);

      // Animate bars toward current RMS
      const halfCount = Math.floor(BAR_COUNT / 2);

      for (let i = 0; i < BAR_COUNT; i++) {
        // Use input RMS for left half, output for right half
        const targetRms = i < halfCount ? inputRms : outputRms;

        // Add slight random jitter to make it feel more alive
        const jitter = running ? (Math.random() - 0.5) * 0.06 : 0;
        const target = Math.max(0, Math.min(1, targetRms + jitter));

        // Smooth towards target
        if (target > barsRef.current[i]) {
          barsRef.current[i] += (target - barsRef.current[i]) * RISE_RATE;
        } else {
          barsRef.current[i] *= DECAY_RATE;
        }

        const amp = barsRef.current[i];
        const barH = Math.max(2, amp * height * 0.9);
        const x    = i * (barWidth + BAR_GAP);
        const y    = (height - barH) / 2;

        ctx.fillStyle = running
          ? i < halfCount ? COLOR_INPUT : COLOR_OUTPUT
          : COLOR_IDLE;

        // Rounded top/bottom caps
        const radius = Math.min(barWidth / 2, 3);
        ctx.beginPath();
        ctx.roundRect(x, y, barWidth, barH, radius);
        ctx.fill();
      }

      frameRef.current = requestAnimationFrame(render);
    };

    frameRef.current = requestAnimationFrame(render);
    return () => cancelAnimationFrame(frameRef.current);
  }, [inputRms, outputRms, running, width, height]);

  return (
    <div className="flex flex-col gap-1">
      {/* Legend */}
      <div className="flex justify-between text-[10px] text-muted-foreground px-0.5">
        <span className="flex items-center gap-1">
          <span className="inline-block h-1.5 w-3 rounded-full bg-emerald-500" />
          Input
        </span>
        <span className="flex items-center gap-1">
          <span className="inline-block h-1.5 w-3 rounded-full bg-emerald-400/60" />
          Output
        </span>
      </div>

      {/* Canvas */}
      <canvas
        ref={canvasRef}
        width={width}
        height={height}
        className="rounded-md"
        style={{ width, height }}
      />

      {/* RMS numbers */}
      <div className="flex justify-between text-[10px] font-mono text-muted-foreground px-0.5">
        <span>{(inputRms  * 100).toFixed(1)}%</span>
        <span>{(outputRms * 100).toFixed(1)}%</span>
      </div>
    </div>
  );
}
