"""
test_inference.py
-----------------
Testing Checkpoint 2 — Pure-Python end-to-end noise suppression.

Loads the exported ONNX (or TorchScript) model, runs it frame-by-frame
on a noisy .wav file, applies the predicted gains in the frequency domain,
and writes a cleaned .wav file.

Usage
~~~~~
    # ONNX (recommended)
    python test_inference.py \
        --model   ./checkpoints/denoiser.onnx \
        --input   /path/to/noisy.wav \
        --output  ./cleaned.wav

    # TorchScript
    python test_inference.py \
        --model   ./checkpoints/denoiser.pt \
        --input   /path/to/noisy.wav \
        --output  ./cleaned.wav
"""

import argparse
import os
import sys

import numpy as np
import soundfile as sf
from scipy.signal.windows import hann

# Reuse constants from feature_extraction
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data_pipeline"))
from feature_extraction import (  # type: ignore[import]
    SAMPLE_RATE, FRAME_SIZE, HOP_SIZE, N_FFT, N_BANDS,
    WINDOW, FILTERBANK,
    band_energies, estimate_pitch, load_wav_mono, build_bark_filterbank,
)


# ---------------------------------------------------------------------------
# Denoiser
# ---------------------------------------------------------------------------

def apply_gains_to_spectrum(noisy_fft: np.ndarray, gains: np.ndarray) -> np.ndarray:
    """
    Apply per-band gains to the complex FFT spectrum.

    noisy_fft : (N_FFT//2+1,)  complex
    gains     : (N_BANDS,)     float32 ∈ [0, 1]

    Returns clean complex spectrum (N_FFT//2+1,) with gains applied.
    """
    # Map band gains back to individual FFT bins by transposing the filterbank
    # Each FFT bin gets a weighted average of gains from overlapping bands.
    bin_gains = FILTERBANK.T @ gains                           # (n_bins,)
    bin_gains = np.clip(bin_gains, 0.0, 1.0)
    return noisy_fft * bin_gains


class ONNXDenoiser:
    def __init__(self, model_path: str) -> None:
        import onnxruntime as ort
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.sess         = ort.InferenceSession(model_path, providers=providers)
        self.num_layers   = self.sess.get_inputs()[1].shape[0]  # h_in dim 0
        self.hidden_size  = self.sess.get_inputs()[1].shape[2]  # h_in dim 2
        self.h            = np.zeros(
            (self.num_layers, 1, self.hidden_size), dtype=np.float32
        )
        print(f"[INFO] ONNX model loaded  |  layers={self.num_layers}, "
              f"hidden={self.hidden_size}")
        print(f"[INFO] Provider: {self.sess.get_providers()[0]}")

    def predict(self, features: np.ndarray) -> np.ndarray:
        """features: (23,) → gains: (22,)"""
        x = features.reshape(1, 1, -1).astype(np.float32)
        outs = self.sess.run(None, {"x": x, "h_in": self.h})
        gains: np.ndarray = np.asarray(outs[0])
        self.h = np.asarray(outs[1])
        return gains.reshape(-1)

    def reset(self) -> None:
        self.h = np.zeros_like(self.h)


class TorchScriptDenoiser:
    def __init__(self, model_path: str) -> None:
        import torch
        self.model = torch.jit.load(model_path, map_location="cpu")
        self.model.eval()
        # Probe hidden state shape from a dummy forward pass
        dummy_x = torch.zeros(1, 1, 23)
        dummy_h = torch.zeros(3, 1, 64)
        try:
            _, h_out = self.model(dummy_x, dummy_h)
            self.num_layers  = h_out.shape[0]
            self.hidden_size = h_out.shape[2]
        except Exception:
            self.num_layers, self.hidden_size = 3, 64
        self.h = torch.zeros(self.num_layers, 1, self.hidden_size)
        import torch
        self.torch = torch
        print(f"[INFO] TorchScript model loaded  |  layers={self.num_layers}, "
              f"hidden={self.hidden_size}")

    def predict(self, features: np.ndarray) -> np.ndarray:
        x = self.torch.from_numpy(features.reshape(1, 1, -1).astype(np.float32))
        with self.torch.no_grad():
            gains, self.h = self.model(x, self.h)
        return gains.numpy().reshape(-1)

    def reset(self) -> None:
        self.h.zero_()


def load_denoiser(model_path: str):
    if model_path.endswith(".onnx"):
        return ONNXDenoiser(model_path)
    elif model_path.endswith(".pt"):
        return TorchScriptDenoiser(model_path)
    else:
        raise ValueError(f"Unknown model format: {model_path}. Use .onnx or .pt")


# ---------------------------------------------------------------------------
# Frame-by-frame processing
# ---------------------------------------------------------------------------

def denoise_wav(model_path: str, input_path: str, output_path: str) -> None:
    signal = load_wav_mono(input_path)
    print(f"[INFO] Input : {input_path} ({len(signal)/SAMPLE_RATE:.2f}s)")

    denoiser   = load_denoiser(model_path)
    n_bins     = N_FFT // 2 + 1
    n_frames   = max(1, (len(signal) - FRAME_SIZE) // HOP_SIZE + 1)

    # Output buffer (overlap-add)
    out_signal = np.zeros(len(signal) + FRAME_SIZE, dtype=np.float32)
    norm_buf   = np.zeros_like(out_signal)

    for i in range(n_frames):
        start = i * HOP_SIZE
        frame = signal[start : start + FRAME_SIZE]
        if len(frame) < FRAME_SIZE:
            frame = np.pad(frame, (0, FRAME_SIZE - len(frame)))

        # Forward FFT
        windowed = frame * WINDOW
        padded   = np.zeros(N_FFT, dtype=np.float32)
        padded[:FRAME_SIZE] = windowed
        fft_cplx = np.fft.rfft(padded).astype(np.complex64)
        mag      = np.abs(fft_cplx).reshape(1, -1)       # (1, n_bins)

        # Features
        feat_bands = band_energies(mag).reshape(-1)        # (22,)
        # Pitch for this frame
        seg = signal[start : start + FRAME_SIZE]
        if len(seg) < FRAME_SIZE:
            seg = np.pad(seg, (0, FRAME_SIZE - len(seg)))
        pitch  = float(estimate_pitch(seg)[0])
        feats  = np.concatenate([feat_bands, [pitch]]).astype(np.float32)  # (23,)

        # Model inference
        gains = denoiser.predict(feats)       # (22,)

        # Apply gains in frequency domain
        clean_fft = apply_gains_to_spectrum(fft_cplx, gains)

        # Inverse FFT and overlap-add
        clean_frame = np.fft.irfft(clean_fft)[:FRAME_SIZE] * WINDOW
        out_signal[start : start + FRAME_SIZE] += clean_frame
        norm_buf[start : start + FRAME_SIZE]   += WINDOW ** 2

    # Normalise overlap contributions
    eps = 1e-8
    norm_buf = np.maximum(norm_buf, eps)
    out_signal /= norm_buf
    out_signal = out_signal[:len(signal)]

    # Peak-normalise output
    peak = np.max(np.abs(out_signal)) + 1e-9
    if peak > 1.0:
        out_signal /= peak

    sf.write(output_path, out_signal, SAMPLE_RATE)
    print(f"[DONE] Cleaned audio written → {os.path.abspath(output_path)}")
    print("       Listen to the output file. If speech is clear and noise is gone, "
          "the AI brain is finished. ✓")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Testing Checkpoint 2: denoise a .wav file with the exported model."
    )
    parser.add_argument("--model",  required=True,  help=".onnx or .pt model path")
    parser.add_argument("--input",  required=True,  help="Noisy input .wav file")
    parser.add_argument("--output", default="./cleaned.wav")
    args = parser.parse_args()
    denoise_wav(args.model, args.input, args.output)


if __name__ == "__main__":
    main()
