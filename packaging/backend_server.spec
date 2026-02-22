# -*- mode: python ; coding: utf-8 -*-
"""
backend_server.spec
-------------------
PyInstaller spec file to freeze backend_server.py into a standalone
executable (backend_server.exe on Windows, backend_server on macOS/Linux).

Usage:
    pyinstaller packaging/backend_server.spec

Output:  dist/backend_server/backend_server.exe   (single-dir bundle)
         dist/backend_server/                       (with all dependencies)
"""

import sys
import os

block_cipher = None

# Root of the project (one level above packaging/)
# SPECPATH is the directory containing this spec file
ROOT = os.path.abspath(os.path.join(SPECPATH, "..")) if os.path.basename(SPECPATH) == 'packaging' else os.path.abspath(os.path.join(os.path.dirname(SPECPATH), ".."))

# Compiled C++ module — adjust path to your CMake build output
CPP_MODULE_WIN   = os.path.join(ROOT, "audio_engine", "build", "ai_audio_engine.cp310-win_amd64.pyd")
if not os.path.exists(CPP_MODULE_WIN):
    # Also check Release subdirectory (MSVC builds)
    CPP_MODULE_WIN = os.path.join(ROOT, "audio_engine", "build", "Release", "ai_audio_engine.pyd")
CPP_MODULE_LINUX = os.path.join(ROOT, "audio_engine", "build", "ai_audio_engine.so")
CPP_MODULE_MACOS = os.path.join(ROOT, "audio_engine", "build", "ai_audio_engine.so")

if sys.platform == "win32":
    cpp_module = CPP_MODULE_WIN
elif sys.platform == "darwin":
    cpp_module = CPP_MODULE_MACOS
else:
    cpp_module = CPP_MODULE_LINUX

# ONNX Runtime native libs are automatically detected, but we also add
# the trained model so it ships inside the bundle.
datas = [
    (os.path.join(ROOT, "model", "checkpoints", "denoiser.onnx"), "model"),
]

# Only bundle cpp module if it exists
binaries = []
if os.path.exists(cpp_module):
    binaries.append((cpp_module, "."))
else:
    print(f"WARNING: C++ module not found at {cpp_module}. "
          "Bundle will run in stub mode. Build with CMake first.")

hidden_imports = [
    "websockets",
    "websockets.legacy.server",
    "asyncio",
    "json",
    "logging",
]

a = Analysis(
    [os.path.join(ROOT, "backend_server", "backend_server.py")],
    pathex=[ROOT, os.path.join(ROOT, "backend_server")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden_imports,
    hookspath=[],
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "PyQt5", "PyQt6"],
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="backend_server",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,        # No console window in production
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=os.path.join(ROOT, "packaging", "icon.ico") if sys.platform == "win32" else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="backend_server",
)
