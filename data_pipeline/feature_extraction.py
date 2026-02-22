"""
feature_extraction.py
----------------------
Converts mixed clean/noisy .wav pairs into frequency-domain features
and ideal gain targets suitable for training the GRU denoising model.

Pipeline per audio frame:
  1. Apply a Hann window to a 20 ms PCM frame
  2. Compute STFT magnitude spectrum
  3. Group FFT bins into 22 Bark-scale frequency bands
  4. Compute ideal ratio mask (IRM) gain per band:
         g_b = sqrt(E_clean_b / (E_clean_b + E_noise_b))
     where E is energy (sum of squared magnitudes) in band b.
  5. Also extract pitch via autocorrelation (single value, normalised).

Output:
    dataset.npz  →  X: (N, SEQ_LEN, 23)   [22 band energies + 1 pitch]
                    Y: (N, SEQ_LEN, 22)   [22 IRM gains]

Usage:
    python feature_extraction.py \
        --mixed_dir ./mixed \
        --out_file  ./dataset.npz \
        --seq_len   64
"""

import argparse
import os
import re
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal.windows import hann
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SAMPLE_RATE    = 16_000
FRAME_SIZE     = 320          # 20 ms @ 16 kHz
HOP_SIZE       = 160          # 10 ms hop  (50 % overlap)
N_FFT          = 512          # FFT size (zero-pad to power-of-two)
N_BANDS        = 22           # Number of Bark bands
FREQ_MIN_HZ    = 20.0
FREQ_MAX_HZ    = 8_000.0      # Nyquist for 16 kHz


# ---------------------------------------------------------------------------
# Bark-scale band edges
# ---------------------------------------------------------------------------

def hz_to_bark(hz: float) -> float:
    """Convert frequency in Hz to Bark scale."""
    return 13.0 * np.arctan(0.00076 * hz) + 3.5 * np.arctan((hz / 7500.0) ** 2)


def build_bark_filterbank(n_fft: int, sr: int, n_bands: int) -> np.ndarray:
    """
    Returns a (n_bands, n_fft//2+1) matrix where each row is a triangular
    filter on the Bark scale.
    """
    n_bins = n_fft // 2 + 1
    freqs  = np.linspace(0, sr / 2, n_bins)
    barks  = np.array([hz_to_bark(f) for f in freqs])

    bark_min = hz_to_bark(FREQ_MIN_HZ)
    bark_max = hz_to_bark(FREQ_MAX_HZ)
    band_edges = np.linspace(bark_min, bark_max, n_bands + 2)  # n_bands+2 edges

    filterbank = np.zeros((n_bands, n_bins), dtype=np.float32)
    for b in range(n_bands):
        lo, ctr, hi = band_edges[b], band_edges[b + 1], band_edges[b + 2]
        for k in range(n_bins):
            bk = barks[k]
            if lo <= bk <= ctr:
                filterbank[b, k] = (bk - lo) / (ctr - lo + 1e-9)
            elif ctr < bk <= hi:
                filterbank[b, k] = (hi - bk) / (hi - ctr + 1e-9)
    return filterbank


WINDOW      = hann(FRAME_SIZE, sym=False).astype(np.float32)
FILTERBANK  = build_bark_filterbank(N_FFT, SAMPLE_RATE, N_BANDS)


# ---------------------------------------------------------------------------
# DSP helpers
# ---------------------------------------------------------------------------

def compute_stft_magnitude(signal: np.ndarray) -> np.ndarray:
    """
    Returns magnitude STFT of shape (n_frames, N_FFT//2+1).
    signal: 1-D float32 mono array.
    """
    n_bins   = N_FFT // 2 + 1
    n_frames = max(1, (len(signal) - FRAME_SIZE) // HOP_SIZE + 1)
    mag      = np.zeros((n_frames, n_bins), dtype=np.float32)

    for i in range(n_frames):
        start = i * HOP_SIZE
        frame = signal[start : start + FRAME_SIZE]
        if len(frame) < FRAME_SIZE:
            frame = np.pad(frame, (0, FRAME_SIZE - len(frame)))
        windowed   = frame * WINDOW
        padded     = np.zeros(N_FFT, dtype=np.float32)
        padded[:FRAME_SIZE] = windowed
        spectrum   = np.fft.rfft(padded)
        mag[i]     = np.abs(spectrum).astype(np.float32)
    return mag


def band_energies(mag: np.ndarray) -> np.ndarray:
    """
    Apply Bark filterbank to magnitude spectrum.
    mag  : (n_frames, n_bins)
    Returns (n_frames, N_BANDS) energy per band.
    """
    power = mag ** 2                           # (n_frames, n_bins)
    energies = power @ FILTERBANK.T            # (n_frames, N_BANDS)
    return np.log1p(energies).astype(np.float32)   # log-compress


def estimate_pitch(signal: np.ndarray) -> np.ndarray:
    """
    Naïve normalised autocorrelation pitch per frame → single scalar ∈ [0,1].
    Returns (n_frames,) array.
    """
    n_frames = max(1, (len(signal) - FRAME_SIZE) // HOP_SIZE + 1)
    pitches  = np.zeros(n_frames, dtype=np.float32)

    lag_min = int(SAMPLE_RATE / 500.0)   # 500 Hz max pitch
    lag_max = int(SAMPLE_RATE / 50.0)    # 50 Hz  min pitch

    for i in range(n_frames):
        start = i * HOP_SIZE
        frame = signal[start : start + FRAME_SIZE].copy()
        if len(frame) < FRAME_SIZE:
            frame = np.pad(frame, (0, FRAME_SIZE - len(frame)))
        frame -= frame.mean()
        energy = float(np.dot(frame, frame)) + 1e-9
        # Autocorrelation via dot product at each lag
        best_corr = 0.0
        for lag in range(lag_min, min(lag_max, FRAME_SIZE)):
            corr = float(np.dot(frame[:FRAME_SIZE - lag], frame[lag:])) / energy
            if corr > best_corr:
                best_corr = corr
        pitches[i] = min(max(best_corr, 0.0), 1.0)
    return pitches


def ideal_ratio_mask(clean_mag: np.ndarray, noisy_mag: np.ndarray) -> np.ndarray:
    """
    Compute the Ideal Ratio Mask (IRM) per Bark band.
    g_b = sqrt(E_clean_b / (E_clean_b + E_noise_b + eps))
    Returns (n_frames, N_BANDS) float32 ∈ [0, 1].
    """
    noise_mag    = noisy_mag - clean_mag          # approximate noise spectrum
    noise_mag    = np.maximum(noise_mag, 0.0)

    E_clean  = (clean_mag ** 2) @ FILTERBANK.T   # (n_frames, N_BANDS)
    E_noise  = (noise_mag ** 2) @ FILTERBANK.T

    gains = np.sqrt(E_clean / (E_clean + E_noise + 1e-9))
    return np.clip(gains, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------

def load_wav_mono(path: str) -> np.ndarray:
    data, sr = sf.read(path, dtype="float32", always_2d=False)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        from scipy.signal import resample
        data = np.asarray(resample(data, int(len(data) * SAMPLE_RATE / sr))).astype(np.float32)
    return data


def process_pair(clean_path: str, noisy_path: str, seq_len: int):
    """
    Extract features from one clean/noisy pair.
    Returns (X_seq_list, Y_seq_list) where each element is a (seq_len, feat_dim) array.
    """
    clean = load_wav_mono(clean_path)
    noisy = load_wav_mono(noisy_path)

    # Align lengths
    min_len = min(len(clean), len(noisy))
    clean, noisy = clean[:min_len], noisy[:min_len]

    clean_mag = compute_stft_magnitude(clean)   # (T, n_bins)
    noisy_mag = compute_stft_magnitude(noisy)

    n_frames = min(clean_mag.shape[0], noisy_mag.shape[0])
    clean_mag, noisy_mag = clean_mag[:n_frames], noisy_mag[:n_frames]

    feat_bands = band_energies(noisy_mag)        # (T, 22) — input features
    pitches    = estimate_pitch(noisy)[:n_frames].reshape(-1, 1)  # (T, 1)
    X_full     = np.concatenate([feat_bands, pitches], axis=1)    # (T, 23)
    Y_full     = ideal_ratio_mask(clean_mag, noisy_mag)            # (T, 22)

    # Slice into non-overlapping sequences of length seq_len
    X_seqs, Y_seqs = [], []
    for start in range(0, n_frames - seq_len + 1, seq_len):
        X_seqs.append(X_full[start : start + seq_len])
        Y_seqs.append(Y_full[start : start + seq_len])
    return X_seqs, Y_seqs


def build_dataset(mixed_dir, out_file: str, seq_len: int) -> None:
    mixed_dir = Path(mixed_dir)

    # Discover pairs by matching clean_<id>.wav ↔ noisy_<id>.wav
    clean_files = sorted(mixed_dir.glob("clean_*.wav"))
    pairs = []
    for cf in clean_files:
        uid = re.search(r"clean_(.+)\.wav", cf.name)
        if uid:
            nf = mixed_dir / f"noisy_{uid.group(1)}.wav"
            if nf.exists():
                pairs.append((str(cf), str(nf)))

    if not pairs:
        raise FileNotFoundError(
            f"No clean_*.wav / noisy_*.wav pairs found in {mixed_dir}.\n"
            "Run mix_dataset.py first."
        )

    print(f"[INFO] Found {len(pairs)} pairs. Extracting features (seq_len={seq_len}) …")

    all_X, all_Y = [], []
    for clean_path, noisy_path in tqdm(pairs, desc="Feature extraction"):
        try:
            Xs, Ys = process_pair(clean_path, noisy_path, seq_len)
            all_X.extend(Xs)
            all_Y.extend(Ys)
        except Exception as exc:
            print(f"[WARN] Skipping {clean_path}: {exc}")

    if not all_X:
        raise RuntimeError("No valid sequences were extracted.")

    X = np.stack(all_X, axis=0)   # (N, seq_len, 23)
    Y = np.stack(all_Y, axis=0)   # (N, seq_len, 22)

    print(f"[INFO] Dataset shape → X: {X.shape}, Y: {Y.shape}")
    np.savez_compressed(out_file, X=X, Y=Y)
    print(f"[DONE] Saved to {os.path.abspath(out_file)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frequency features from mixed audio pairs.")
    parser.add_argument("--mixed_dir", required=True)
    parser.add_argument("--out_file",  default="./dataset.npz")
    parser.add_argument("--seq_len",   type=int, default=64,
                        help="Number of frames per training sequence (default: 64)")
    args = parser.parse_args()
    build_dataset(args.mixed_dir, args.out_file, args.seq_len)


if __name__ == "__main__":
    main()
