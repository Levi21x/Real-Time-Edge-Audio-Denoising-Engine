/**
 * useAudioEngine.ts
 * -----------------
 * React hook that manages the WebSocket connection to backend_server.py
 * and exposes a clean API to the UI components.
 */

import { useCallback, useEffect, useRef, useState } from "react";

const WS_URL = "ws://127.0.0.1:8765";
const RECONNECT_DELAY_MS = 2_000;

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface AudioDevice {
  index: number;
  name: string;
  max_input_channels: number;
  max_output_channels: number;
  default_sample_rate: number;
}

export interface VolumeLevel {
  input: number;
  output: number;
}

export interface EngineState {
  connected: boolean;
  running: boolean;
  bypass: boolean;
  devices: AudioDevice[];
  volume: VolumeLevel;
  error: string | null;
}

export interface EngineActions {
  listDevices: () => void;
  startEngine: (inputDevice: number, outputDevice: number, useCuda?: boolean) => void;
  stopEngine: () => void;
  setBypass: (bypass: boolean) => void;
}

// ---------------------------------------------------------------------------
// Hook
// ---------------------------------------------------------------------------

export function useAudioEngine(): EngineState & EngineActions {
  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const [connected, setConnected] = useState(false);
  const [running,   setRunning]   = useState(false);
  const [bypass,    setBypassState] = useState(false);
  const [devices,   setDevices]   = useState<AudioDevice[]>([]);
  const [volume,    setVolume]     = useState<VolumeLevel>({ input: 0, output: 0 });
  const [error,     setError]      = useState<string | null>(null);

  // -----------------------------------------------------------------------
  // Send helper
  // -----------------------------------------------------------------------
  const send = useCallback((msg: object) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(msg));
    }
  }, []);

  // -----------------------------------------------------------------------
  // Message handler
  // -----------------------------------------------------------------------
  const handleMessage = useCallback((event: MessageEvent) => {
    try {
      const msg = JSON.parse(event.data as string);
      switch (msg.type) {
        case "devices":
          setDevices(msg.devices ?? []);
          break;
        case "status":
          setRunning(!!msg.running);
          setBypassState(!!msg.bypass);
          break;
        case "volume":
          setVolume({ input: msg.input ?? 0, output: msg.output ?? 0 });
          break;
        case "error":
          setError(msg.message ?? "Unknown error");
          break;
        case "pong":
          break;
        default:
          break;
      }
    } catch {
      // ignore malformed messages
    }
  }, []);

  // -----------------------------------------------------------------------
  // WebSocket connection management
  // -----------------------------------------------------------------------
  const connect = useCallback(() => {
    if (wsRef.current) {
      wsRef.current.onopen    = null;
      wsRef.current.onclose   = null;
      wsRef.current.onmessage = null;
      wsRef.current.onerror   = null;
      wsRef.current.close();
    }

    const ws = new WebSocket(WS_URL);
    wsRef.current = ws;

    ws.onopen = () => {
      setConnected(true);
      setError(null);
      // On connect, request device list immediately
      ws.send(JSON.stringify({ type: "list_devices" }));
    };

    ws.onclose = () => {
      setConnected(false);
      setRunning(false);
      // Auto-reconnect
      reconnectTimer.current = setTimeout(connect, RECONNECT_DELAY_MS);
    };

    ws.onerror = () => {
      setError("Cannot connect to backend. Is backend_server.py running?");
    };

    ws.onmessage = handleMessage;
  }, [handleMessage]);

  useEffect(() => {
    connect();
    return () => {
      if (reconnectTimer.current) clearTimeout(reconnectTimer.current);
      wsRef.current?.close();
    };
  }, [connect]);

  // -----------------------------------------------------------------------
  // Keep-alive ping
  // -----------------------------------------------------------------------
  useEffect(() => {
    const timer = setInterval(() => {
      if (wsRef.current?.readyState === WebSocket.OPEN) {
        wsRef.current.send(JSON.stringify({ type: "ping" }));
      }
    }, 15_000);
    return () => clearInterval(timer);
  }, []);

  // -----------------------------------------------------------------------
  // Actions
  // -----------------------------------------------------------------------
  const listDevices = useCallback(() => {
    send({ type: "list_devices" });
  }, [send]);

  const startEngine = useCallback(
    (inputDevice: number, outputDevice: number, useCuda = false) => {
      setError(null);
      send({ type: "start", input_device: inputDevice, output_device: outputDevice, use_cuda: useCuda });
    },
    [send]
  );

  const stopEngine = useCallback(() => {
    send({ type: "stop" });
  }, [send]);

  const setBypass = useCallback(
    (newBypass: boolean) => {
      send({ type: "set_bypass", bypass: newBypass });
    },
    [send]
  );

  return {
    connected,
    running,
    bypass,
    devices,
    volume,
    error,
    listDevices,
    startEngine,
    stopEngine,
    setBypass,
  };
}
