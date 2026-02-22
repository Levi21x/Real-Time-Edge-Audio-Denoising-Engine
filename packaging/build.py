"""
build.py
--------
Master build script that orchestrates the entire release pipeline:

  Step 1  Build C++ audio engine              cmake --build
  Step 2  Freeze Python backend               pyinstaller
  Step 3  Build Tauri / React GUI             tauri build
  Step 4  (Windows) Create installer         ISCC installer.iss

Usage:
    python packaging/build.py [--skip-cpp] [--skip-py] [--skip-tauri] [--skip-installer]

All steps can be skipped individually for incremental builds.
"""

import argparse
import os
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def run(cmd: list[str], cwd: str | None = None, desc: str = "") -> None:
    print(f"\n{'='*60}")
    if desc:
        print(f"  {desc}")
    print(f"  CMD: {' '.join(cmd)}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, cwd=cwd)
    if result.returncode != 0:
        print(f"[ERROR] Command failed (exit {result.returncode})")
        sys.exit(result.returncode)


# ---------------------------------------------------------------------------
# Step 1 – C++ audio engine
# ---------------------------------------------------------------------------

def build_cpp(args) -> None:
    engine_dir  = os.path.join(ROOT, "audio_engine")
    build_dir   = os.path.join(engine_dir, "build")
    os.makedirs(build_dir, exist_ok=True)

    cmake_args = [
        "cmake",
        "..",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DONNXRUNTIME_ROOT={args.onnxruntime_root}",
    ]
    if args.portaudio_root:
        cmake_args.append(f"-DPORTAUDIO_ROOT={args.portaudio_root}")

    run(cmake_args,  cwd=build_dir, desc="Configure C++ project (CMake)")
    run(
        ["cmake", "--build", ".", "--config", "Release", "--parallel"],
        cwd=build_dir,
        desc="Build C++ audio engine",
    )
    print("[OK] C++ engine built.")


# ---------------------------------------------------------------------------
# Step 2 – PyInstaller freeze
# ---------------------------------------------------------------------------

def build_python(args) -> None:
    spec_path = os.path.join(ROOT, "packaging", "backend_server.spec")
    run(
        [sys.executable, "-m", "PyInstaller", "--clean", spec_path],
        cwd=ROOT,
        desc="Freeze Python backend with PyInstaller",
    )
    print("[OK] Python backend frozen.")


# ---------------------------------------------------------------------------
# Step 3 – Tauri build
# ---------------------------------------------------------------------------

def build_tauri(args) -> None:
    gui_dir = os.path.join(ROOT, "gui")

    # Install npm dependencies if needed
    if not os.path.exists(os.path.join(gui_dir, "node_modules")):
        run(["npm", "install"], cwd=gui_dir, desc="npm install (GUI dependencies)")

    # Copy frozen backend to src-tauri resources so Tauri can bundle it
    backend_src = os.path.join(ROOT, "dist", "backend_server")
    backend_dst = os.path.join(gui_dir, "src-tauri", "resources", "backend")
    if os.path.exists(backend_src):
        if os.path.exists(backend_dst):
            shutil.rmtree(backend_dst)
        shutil.copytree(backend_src, backend_dst)
        print(f"[INFO] Backend copied to Tauri resources: {backend_dst}")
    else:
        print("[WARN] Frozen backend not found. Run step 2 first, or skip.")

    run(
        ["npm", "run", "tauri", "build"],
        cwd=gui_dir,
        desc="Build Tauri application",
    )
    print("[OK] Tauri app built.")


# ---------------------------------------------------------------------------
# Step 4 – Windows installer (Inno Setup)
# ---------------------------------------------------------------------------

def build_installer(args) -> None:
    if sys.platform != "win32":
        print("[SKIP] Inno Setup installer is Windows-only.")
        return

    iscc = shutil.which("ISCC") or shutil.which("iscc")
    if not iscc:
        # Common install location
        candidate = r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
        if os.path.exists(candidate):
            iscc = candidate
        else:
            print("[WARN] ISCC not found in PATH. Install Inno Setup and add to PATH.")
            return

    iss_path = os.path.join(ROOT, "packaging", "installer.iss")
    run([iscc, iss_path], cwd=ROOT, desc="Build Windows installer (Inno Setup)")
    print("[OK] Installer built → dist/installer/")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Master build script for AI Denoiser.")
    parser.add_argument("--skip-cpp",       action="store_true")
    parser.add_argument("--skip-py",        action="store_true")
    parser.add_argument("--skip-tauri",     action="store_true")
    parser.add_argument("--skip-installer", action="store_true")
    parser.add_argument(
        "--onnxruntime-root",
        default=os.environ.get("ONNXRUNTIME_ROOT", ""),
        help="Path to ONNX Runtime SDK (required for C++ build)",
    )
    parser.add_argument(
        "--portaudio-root",
        default=os.environ.get("PORTAUDIO_ROOT", ""),
        help="Path to PortAudio SDK (optional if found via vcpkg)",
    )
    args = parser.parse_args()

    print("\n" + "="*60)
    print("  AI Denoiser — Release Build Pipeline")
    print("="*60)

    if not args.skip_cpp:
        build_cpp(args)
    else:
        print("[SKIP] C++ build")

    if not args.skip_py:
        build_python(args)
    else:
        print("[SKIP] Python freeze")

    if not args.skip_tauri:
        build_tauri(args)
    else:
        print("[SKIP] Tauri build")

    if not args.skip_installer:
        build_installer(args)
    else:
        print("[SKIP] Installer build")

    print("\n" + "="*60)
    print("  Build complete!")
    print("="*60)


if __name__ == "__main__":
    main()
