"""
download_dataset.py
-------------------
Downloads and organises the Microsoft Scalable Noisy Speech Dataset (MS-SNSD).

Usage:
    python download_dataset.py --out_dir ./ms_snsd

The script clones the official GitHub repo (which is the canonical distribution
method) and organises the files into clean_speech/ and noise/ sub-folders ready
for the feature-extraction step.
"""

import argparse
import os
import subprocess
import shutil
import sys

MS_SNSD_REPO = "https://github.com/microsoft/MS-SNSD.git"


def run(cmd: list[str], cwd: str | None = None) -> None:
    """Run a subprocess command and raise on failure."""
    print(f"[CMD] {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=cwd)
    if result.returncode != 0:
        print(f"[ERROR] Command failed with exit code {result.returncode}")
        sys.exit(1)


def download_ms_snsd(out_dir: str) -> None:
    """Clone MS-SNSD repository to out_dir."""
    repo_dir = os.path.join(out_dir, "MS-SNSD")

    if os.path.exists(repo_dir):
        print(f"[INFO] Repository already exists at {repo_dir}. Skipping clone.")
    else:
        os.makedirs(out_dir, exist_ok=True)
        print(f"[INFO] Cloning MS-SNSD into {repo_dir} ...")
        run(["git", "clone", "--depth=1", MS_SNSD_REPO, repo_dir])

    # Organise into clean/ and noise/
    clean_dst = os.path.join(out_dir, "clean_speech")
    noise_dst = os.path.join(out_dir, "noise")
    os.makedirs(clean_dst, exist_ok=True)
    os.makedirs(noise_dst, exist_ok=True)

    # MS-SNSD keeps clean speech under CleanSpeech_training/
    # and noise under noise_train/
    clean_src = os.path.join(repo_dir, "CleanSpeech_training")
    noise_src = os.path.join(repo_dir, "noise_train")

    if os.path.exists(clean_src):
        for f in os.listdir(clean_src):
            src_path = os.path.join(clean_src, f)
            dst_path = os.path.join(clean_dst, f)
            if not os.path.exists(dst_path):
                shutil.copy2(src_path, dst_path)
        print(f"[INFO] Clean speech files staged → {clean_dst}")
    else:
        print(
            "[WARN] CleanSpeech_training not found. "
            "Run the MS-SNSD noisyspeech_synthesizer.cfg script first."
        )

    if os.path.exists(noise_src):
        for f in os.listdir(noise_src):
            src_path = os.path.join(noise_src, f)
            dst_path = os.path.join(noise_dst, f)
            if not os.path.exists(dst_path):
                shutil.copy2(src_path, dst_path)
        print(f"[INFO] Noise files staged → {noise_dst}")
    else:
        print(
            "[WARN] noise_train not found. "
            "Ensure the MS-SNSD repo structure is intact."
        )

    print("[DONE] Dataset download complete.")
    print(f"       Clean speech : {clean_dst}")
    print(f"       Noise        : {noise_dst}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and stage the MS-SNSD dataset."
    )
    parser.add_argument(
        "--out_dir",
        default="./ms_snsd",
        help="Directory where the dataset will be stored (default: ./ms_snsd)",
    )
    args = parser.parse_args()
    download_ms_snsd(os.path.abspath(args.out_dir))


if __name__ == "__main__":
    main()
