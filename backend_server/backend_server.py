"""
backend_server.py
-----------------
WebSocket server that acts as the IPC bridge between the Tauri/React GUI
and the C++ ai_audio_engine module.

Architecture:
  Tauri React frontend  ←→  ws://localhost:8765  ←→  this server  ←→  ai_audio_engine (C++)

Message protocol (JSON):
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Client → Server                                                     │
  ├────────────────────────┬────────────────────────────────────────────┤
  │ {"type":"list_devices"}│ Request list of audio devices              │
  │ {"type":"start",       │ Start the denoising engine                 │
  │  "input_device": int,  │                                            │
  │  "output_device": int, │                                            │
  │  "use_cuda": bool}     │                                            │
  │ {"type":"stop"}        │ Stop the engine                            │
  │ {"type":"set_bypass",  │ Toggle bypass mode                         │
  │  "bypass": bool}       │                                            │
  │ {"type":"ping"}        │ Keep-alive                                 │
  ├────────────────────────┴────────────────────────────────────────────┤
  │ Server → Client (broadcasts)                                        │
  ├────────────────────────┬────────────────────────────────────────────┤
  │ {"type":"devices",     │ Response to list_devices                   │
  │  "devices": [...]}     │                                            │
  │ {"type":"status",      │ Engine state change                        │
  │  "running": bool,      │                                            │
  │  "bypass": bool}       │                                            │
  │ {"type":"volume",      │ Real-time RMS levels (60 fps)              │
  │  "input": float,       │                                            │
  │  "output": float}      │                                            │
  │ {"type":"error",       │ Error notification                         │
  │  "message": str}       │                                            │
  │ {"type":"pong"}        │ Reply to ping                              │
  └────────────────────────┴────────────────────────────────────────────┘

Usage:
    python backend_server.py --model ./model/checkpoints/denoiser.onnx [--port 8765]
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import time

import websockets
from websockets.legacy.server import WebSocketServerProtocol  # type: ignore[import]

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("backend")

# ---------------------------------------------------------------------------
# Try to import the compiled C++ module.
# If not built yet, use a stub so the server still starts for GUI development.
# ---------------------------------------------------------------------------
try:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "audio_engine", "build", "Release"))
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "audio_engine", "build"))
    import ai_audio_engine as _cpp_engine  # type: ignore[import]
    log.info("ai_audio_engine C++ module loaded.")
    CPP_AVAILABLE = True
except ImportError:
    log.warning(
        "ai_audio_engine not found. "
        "Running in STUB mode — audio processing disabled.\n"
        "Build the C++ module with CMake first:\n"
        "  cd audio_engine && mkdir build && cd build\n"
        "  cmake .. -DONNXRUNTIME_ROOT=<path> && cmake --build . --config Release"
    )
    CPP_AVAILABLE = False
    _cpp_engine   = None


# ---------------------------------------------------------------------------
# Stub engine for GUI development without the compiled C++ module
# ---------------------------------------------------------------------------

class StubEngine:
    """Mimics the ai_audio_engine.AudioEngine API for GUI development."""

    _FAKE_DEVICES = [
        {"index": 0, "name": "Microphone (Realtek HD Audio)",
         "max_input_channels": 2, "max_output_channels": 0, "default_sample_rate": 48000},
        {"index": 1, "name": "Speakers (Realtek HD Audio)",
         "max_input_channels": 0, "max_output_channels": 2, "default_sample_rate": 48000},
        {"index": 2, "name": "VB-Audio Virtual Cable",
         "max_input_channels": 2, "max_output_channels": 2, "default_sample_rate": 48000},
        {"index": 3, "name": "CABLE Input (VB-Audio Virtual Cable)",
         "max_input_channels": 0, "max_output_channels": 2, "default_sample_rate": 48000},
    ]

    def __init__(self, model_path: str, use_cuda: bool = False) -> None:
        log.info(f"[STUB] Initialised with model={model_path}, cuda={use_cuda}")
        self._running  = False
        self._bypass   = False
        self._volume_cb = None

    def list_devices(self):
        return self._FAKE_DEVICES

    def set_input_device(self, idx: int):
        log.info(f"[STUB] set_input_device({idx})")

    def set_output_device(self, idx: int):
        log.info(f"[STUB] set_output_device({idx})")

    def start(self):
        self._running = True
        log.info("[STUB] start()")

    def stop(self):
        self._running = False
        log.info("[STUB] stop()")

    def is_running(self) -> bool:
        return self._running

    def set_bypass(self, bypass: bool):
        self._bypass = bypass
        log.info(f"[STUB] set_bypass({bypass})")

    def get_input_rms(self) -> float:
        import math, time as t
        return abs(math.sin(t.time() * 3.0)) * 0.5 if self._running else 0.0

    def get_output_rms(self) -> float:
        import math, time as t
        return abs(math.sin(t.time() * 3.0)) * 0.45 if (self._running and not self._bypass) else self.get_input_rms()

    def set_volume_callback(self, cb):
        self._volume_cb = cb


# ---------------------------------------------------------------------------
# Server state
# ---------------------------------------------------------------------------

class ServerState:
    def __init__(self, model_path: str) -> None:
        self.model_path = model_path
        self.engine     = None         # AudioEngine instance
        self.clients: set[WebSocketServerProtocol] = set()
        self._volume_broadcast_task = None

    def _create_engine(self, use_cuda: bool = False):
        if CPP_AVAILABLE:
            return _cpp_engine.AudioEngine(self.model_path, use_cuda)
        else:
            return StubEngine(self.model_path, use_cuda)


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------

async def broadcast(state: ServerState, message: dict) -> None:
    """Send a JSON message to all connected clients."""
    if not state.clients:
        return
    payload = json.dumps(message)
    await asyncio.gather(
        *[client.send(payload) for client in state.clients],
        return_exceptions=True,
    )


async def volume_broadcast_loop(state: ServerState) -> None:
    """Pushes RMS volume data to all clients at ~30 fps."""
    while True:
        await asyncio.sleep(1 / 30)
        if state.engine and state.engine.is_running():
            await broadcast(state, {
                "type":   "volume",
                "input":  round(state.engine.get_input_rms(),  4),
                "output": round(state.engine.get_output_rms(), 4),
            })


async def handle_message(state: ServerState, ws: WebSocketServerProtocol, raw: str) -> None:
    """Route an incoming message to the appropriate handler."""
    try:
        msg = json.loads(raw)
    except json.JSONDecodeError:
        await ws.send(json.dumps({"type": "error", "message": "Invalid JSON"}))
        return

    msg_type = msg.get("type", "")

    if msg_type == "ping":
        await ws.send(json.dumps({"type": "pong"}))

    elif msg_type == "list_devices":
        if state.engine is None:
            # Create a temporary engine just for device listing
            tmp = state._create_engine()
            devices = tmp.list_devices()
        else:
            devices = state.engine.list_devices()
        await ws.send(json.dumps({"type": "devices", "devices": devices}))

    elif msg_type == "start":
        if state.engine and state.engine.is_running():
            state.engine.stop()

        use_cuda    = msg.get("use_cuda", False)
        input_dev   = msg.get("input_device",  -1)
        output_dev  = msg.get("output_device", -1)

        try:
            state.engine = state._create_engine(use_cuda)
            if input_dev  >= 0: state.engine.set_input_device(input_dev)
            if output_dev >= 0: state.engine.set_output_device(output_dev)
            state.engine.start()

            await broadcast(state, {
                "type":    "status",
                "running": True,
                "bypass":  False,
            })
            log.info(f"Engine started (in={input_dev}, out={output_dev}, cuda={use_cuda})")
        except Exception as e:
            log.error(f"Failed to start engine: {e}")
            await broadcast(state, {"type": "error", "message": str(e)})

    elif msg_type == "stop":
        if state.engine:
            try:
                state.engine.stop()
            except Exception as e:
                log.warning(f"Error stopping engine: {e}")
        await broadcast(state, {"type": "status", "running": False, "bypass": False})

    elif msg_type == "set_bypass":
        bypass = bool(msg.get("bypass", False))
        if state.engine:
            state.engine.set_bypass(bypass)
        await broadcast(state, {
            "type":    "status",
            "running": state.engine.is_running() if state.engine else False,
            "bypass":  bypass,
        })

    else:
        await ws.send(json.dumps({"type": "error", "message": f"Unknown type: {msg_type}"}))


# ---------------------------------------------------------------------------
# Connection lifecycle
# ---------------------------------------------------------------------------

async def connection_handler(
    state: ServerState,
    ws: WebSocketServerProtocol,
) -> None:
    state.clients.add(ws)
    log.info(f"Client connected: {ws.remote_address}  (total: {len(state.clients)})")

    # Send initial status
    running = state.engine.is_running() if state.engine else False
    await ws.send(json.dumps({"type": "status", "running": running, "bypass": False}))

    try:
        async for raw in ws:
            await handle_message(state, ws, raw)
    except websockets.exceptions.ConnectionClosedOK:
        pass
    except websockets.exceptions.ConnectionClosedError as e:
        log.warning(f"Connection closed with error: {e}")
    finally:
        state.clients.discard(ws)
        log.info(f"Client disconnected: {ws.remote_address}  (total: {len(state.clients)})")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

async def main_async(model_path: str, host: str, port: int) -> None:
    state = ServerState(model_path)

    # Start the volume broadcast background task
    asyncio.create_task(volume_broadcast_loop(state))

    async with websockets.serve(
        lambda ws: connection_handler(state, ws),
        host,
        port,
        ping_interval=20,
        ping_timeout=40,
    ) as server:
        log.info(f"Backend server listening on ws://{host}:{port}")
        log.info(f"Model: {os.path.abspath(model_path)}")
        await asyncio.Future()  # run forever


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Audio Denoiser backend WebSocket server.")
    parser.add_argument("--model", default="./model/checkpoints/denoiser.onnx",
                        help="Path to the .onnx denoiser model")
    parser.add_argument("--host",  default="127.0.0.1")
    parser.add_argument("--port",  type=int, default=8765)
    args = parser.parse_args()

    if not os.path.exists(args.model) and CPP_AVAILABLE:
        log.warning(f"Model not found at {args.model}. "
                    "Train and export the model first, or run with stub mode (no model needed).")

    try:
        asyncio.run(main_async(args.model, args.host, args.port))
    except KeyboardInterrupt:
        log.info("Server stopped by user.")


if __name__ == "__main__":
    main()
