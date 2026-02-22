"""
mix_dataset.py
--------------
Dynamically mixes clean speech clips with noise clips at varying
Signal-to-Noise Ratios (SNR) to produce synthetic noisy training pairs.

Usage:
    python mix_dataset.py \
        --clean_dir  ./ms_snsd/clean_speech \
        --noise_dir  ./ms_snsd/noise \
        --out_dir    ./mixed \
        --num_pairs  5000 \
        --snr_min    0 \
        --snr_max    20

Outputs:
    mixed/
        clean_<uuid>.wav
        noisy_<uuid>.wav
"""

import argparse
import os
import random
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
from tqdm import tqdm


SAMPLE_RATE = 16_000          # All audio resampled to 16 kHz
CLIP_DURATION_SEC = 3.0       # 3-second clips


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_random_segment(path: str, duration_sec: float, sr: int) -> np.ndarray:
    """Load a random contiguous segment of exactly `duration_sec` seconds."""
    n_samples = int(duration_sec * sr)
    data, file_sr = sf.read(path, dtype="float32", always_2d=False)

    # Convert stereo → mono
    if data.ndim == 2:
        data = data.mean(axis=1)

    # Resample naively with scipy if sample rate differs
    if file_sr != sr:
        from scipy.signal import resample
        target_len = int(len(data) * sr / file_sr)
        data = np.asarray(resample(data, target_len)).astype(np.float32)

    # Pad if too short
    if len(data) < n_samples:
        repeats = int(np.ceil(n_samples / len(data)))
        data = np.tile(data, repeats)

    # Random crop
    start = random.randint(0, len(data) - n_samples)
    return data[start : start + n_samples]


def rms(signal: np.ndarray) -> float:
    return float(np.sqrt(np.mean(signal ** 2)) + 1e-9)


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> tuple:
    """
    Scale `noise` so that the SNR between `speech` and `noise` equals `snr_db`.
    Returns the mixed (noisy) signal, clipped to [-1, 1].
    """
    speech_rms = rms(speech)
    noise_rms  = rms(noise)

    # Desired noise RMS from the SNR equation: SNR = 20 * log10(S_rms / N_rms)
    target_noise_rms = speech_rms / (10 ** (snr_db / 20.0))
    scale = target_noise_rms / noise_rms
    noisy = speech + noise * scale
    # Normalise to prevent clipping while preserving relative levels
    peak = np.max(np.abs(noisy)) + 1e-9
    if peak > 1.0:
        noisy /= peak
        speech = speech / peak
    noisy = np.clip(noisy, -1.0, 1.0)
    return speech, noisy


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def generate_pairs(
    clean_dir: str,
    noise_dir: str,
    out_dir: str,
    num_pairs: int,
    snr_min: float,
    snr_max: float,
) -> None:
    clean_files = list(Path(clean_dir).rglob("*.wav"))
    noise_files  = list(Path(noise_dir).rglob("*.wav"))

    if not clean_files:
        raise FileNotFoundError(f"No .wav files found in {clean_dir}")
    if not noise_files:
        raise FileNotFoundError(f"No .wav files found in {noise_dir}")

    print(f"[INFO] Found {len(clean_files)} clean files, {len(noise_files)} noise files.")
    print(f"[INFO] Generating {num_pairs} pairs at SNR [{snr_min}, {snr_max}] dB …")

    os.makedirs(out_dir, exist_ok=True)

    for _ in tqdm(range(num_pairs), desc="Mixing"):
        clean_path = random.choice(clean_files)
        noise_path = random.choice(noise_files)
        snr_db     = random.uniform(snr_min, snr_max)

        try:
            clean_seg = load_random_segment(str(clean_path), CLIP_DURATION_SEC, SAMPLE_RATE)
            noise_seg = load_random_segment(str(noise_path), CLIP_DURATION_SEC, SAMPLE_RATE)
            clean_seg, noisy_seg = mix_at_snr(clean_seg, noise_seg, snr_db)
        except Exception as exc:
            print(f"[WARN] Skipping pair ({clean_path.name}, {noise_path.name}): {exc}")
            continue

        uid = uuid.uuid4().hex[:12]
        sf.write(os.path.join(out_dir, f"clean_{uid}.wav"), clean_seg, SAMPLE_RATE)
        sf.write(os.path.join(out_dir, f"noisy_{uid}.wav"), noisy_seg, SAMPLE_RATE)

    print(f"[DONE] Mixed pairs saved to {os.path.abspath(out_dir)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Mix clean speech + noise at varying SNR.")
    parser.add_argument("--clean_dir", required=True, help="Directory of clean speech .wav files")
    parser.add_argument("--noise_dir",  required=True, help="Directory of noise .wav files")
    parser.add_argument("--out_dir",    default="./mixed", help="Output directory for mixed pairs")
    parser.add_argument("--num_pairs",  type=int, default=5000)
    parser.add_argument("--snr_min",    type=float, default=0.0)
    parser.add_argument("--snr_max",    type=float, default=20.0)
    args = parser.parse_args()

    generate_pairs(
        clean_dir=os.path.abspath(args.clean_dir),
        noise_dir=os.path.abspath(args.noise_dir),
        out_dir=os.path.abspath(args.out_dir),
        num_pairs=args.num_pairs,
        snr_min=args.snr_min,
        snr_max=args.snr_max,
    )


if __name__ == "__main__":
    main()
