#pragma once
/*
 * dsp.h
 * -----
 * Digital Signal Processing utilities for the real-time denoising engine.
 *
 * Responsibilities:
 *  - Hann window pre-computation
 *  - Short-Time Fourier Transform (STFT) via KissFFT
 *  - Bark-scale filterbank for 22-band feature extraction
 *  - Inverse STFT with overlap-add reconstruction
 *  - Per-band gain application
 */

#include <array>
#include <complex>
#include <vector>
#include <cstdint>

// KissFFT
extern "C" {
#include "kiss_fft.h"
#include "kiss_fftr.h"
}

namespace dsp {

// ---------------------------------------------------------------------------
// Constants (must match Python feature_extraction.py)
// ---------------------------------------------------------------------------
static constexpr int SAMPLE_RATE  = 48'000;   // 48 kHz for PortAudio
static constexpr int FRAME_SIZE   = 480;       // 10 ms @ 48 kHz
static constexpr int HOP_SIZE     = 240;       // 50 % overlap
static constexpr int N_FFT        = 512;       // zero-pad to 512
static constexpr int N_BINS       = N_FFT / 2 + 1;          // 257
static constexpr int N_BANDS      = 22;
static constexpr float FREQ_MIN   = 20.0f;
static constexpr float FREQ_MAX   = 8'000.0f;

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------
using FrameF  = std::array<float,   FRAME_SIZE>;
using BinsC   = std::array<kiss_fft_cpx, N_BINS>;
using BinMags = std::array<float, N_BINS>;
using BandVec = std::array<float, N_BANDS>;

// ---------------------------------------------------------------------------
// DSP class — owns FFT plans and pre-computed tables (not thread-safe)
// ---------------------------------------------------------------------------
class DSP {
public:
    DSP();
    ~DSP();

    // Disable copy (FFT plans are non-trivially managed)
    DSP(const DSP&)            = delete;
    DSP& operator=(const DSP&) = delete;

    /**
     * Forward STFT: PCM frame → complex frequency bins.
     * Applies the Hann window internally.
     * @param pcm   Input frame (FRAME_SIZE samples)
     * @param bins  Output complex spectrum (N_BINS bins)
     */
    void stft(const FrameF& pcm, BinsC& bins) const;

    /**
     * Inverse STFT: complex frequency bins → PCM frame.
     * Returns the windowed output ready for overlap-add.
     * @param bins  Complex spectrum (N_BINS bins)
     * @param pcm   Output PCM frame (FRAME_SIZE samples)
     */
    void istft(const BinsC& bins, FrameF& pcm) const;

    /**
     * Extract 22 Bark-band log-energy features from a magnitude spectrum.
     * @param bins   Complex spectrum (N_BINS)
     * @param bands  Output band log-energies (N_BANDS)
     */
    void extractBandFeatures(const BinsC& bins, BandVec& bands) const;

    /**
     * Apply per-band gains to the complex spectrum (in-place).
     * Maps band gains back to individual FFT bins via Bark filterbank.
     * @param bins   Complex spectrum (modified in-place)
     * @param gains  Per-band gains ∈ [0, 1]
     */
    void applyGains(BinsC& bins, const BandVec& gains) const;

    /**
     * Naive normalised autocorrelation pitch estimate for one frame.
     * Returns a single value ∈ [0, 1].
     */
    float estimatePitch(const FrameF& pcm) const;

private:
    // KissFFT plans
    kiss_fftr_cfg  m_fftPlan;
    kiss_fftr_cfg  m_ifftPlan;

    // Pre-computed tables
    std::array<float, FRAME_SIZE>          m_hannWindow;
    std::array<std::array<float, N_BINS>, N_BANDS> m_filterbank; // [band][bin]
    std::array<float, N_BINS>              m_binNorm;  // IFFT normalisation

    void buildHannWindow();
    void buildBarkFilterbank();
    static float hzToBark(float hz);
};

} // namespace dsp
