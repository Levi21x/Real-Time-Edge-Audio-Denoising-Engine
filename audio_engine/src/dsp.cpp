/*
 * dsp.cpp
 * -------
 * Implementation of the DSP class defined in dsp.h.
 */

#include "dsp.h"

#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <numeric>
#include <cstring>

namespace dsp {

// ---------------------------------------------------------------------------
// Construction / destruction
// ---------------------------------------------------------------------------

DSP::DSP()
{
    // Allocate KissFFT plans
    m_fftPlan  = kiss_fftr_alloc(N_FFT, 0 /*forward*/, nullptr, nullptr);
    m_ifftPlan = kiss_fftr_alloc(N_FFT, 1 /*inverse*/, nullptr, nullptr);
    if (!m_fftPlan || !m_ifftPlan) {
        throw std::runtime_error("DSP: Failed to allocate KissFFT plans.");
    }

    buildHannWindow();
    buildBarkFilterbank();

    // IFFT output normalisation factor (KissFFT does NOT normalise)
    float inv = 1.0f / static_cast<float>(N_FFT);
    m_binNorm.fill(inv);
}

DSP::~DSP()
{
    if (m_fftPlan)  kiss_fftr_free(m_fftPlan);
    if (m_ifftPlan) kiss_fftr_free(m_ifftPlan);
}

// ---------------------------------------------------------------------------
// Window
// ---------------------------------------------------------------------------

void DSP::buildHannWindow()
{
    for (int i = 0; i < FRAME_SIZE; ++i) {
        m_hannWindow[i] = 0.5f * (1.0f - std::cos(
            2.0f * static_cast<float>(M_PI) * i / static_cast<float>(FRAME_SIZE)));
    }
}

// ---------------------------------------------------------------------------
// Bark filterbank
// ---------------------------------------------------------------------------

float DSP::hzToBark(float hz)
{
    return 13.0f * std::atan(0.00076f * hz)
         + 3.5f  * std::atan(std::pow(hz / 7500.0f, 2.0f));
}

void DSP::buildBarkFilterbank()
{
    // Frequency of each FFT bin
    std::array<float, N_BINS> binFreqs{};
    for (int k = 0; k < N_BINS; ++k) {
        binFreqs[k] = static_cast<float>(k) * SAMPLE_RATE / static_cast<float>(N_FFT);
    }

    std::array<float, N_BINS> binBarks{};
    for (int k = 0; k < N_BINS; ++k) {
        binBarks[k] = hzToBark(binFreqs[k]);
    }

    float barkMin = hzToBark(FREQ_MIN);
    float barkMax = hzToBark(FREQ_MAX);

    // N_BANDS+2 edge values on the Bark scale
    std::array<float, N_BANDS + 2> edges{};
    for (int b = 0; b < N_BANDS + 2; ++b) {
        edges[b] = barkMin + (barkMax - barkMin) *
                   static_cast<float>(b) / static_cast<float>(N_BANDS + 1);
    }

    // Triangular filters
    for (int b = 0; b < N_BANDS; ++b) {
        float lo  = edges[b];
        float ctr = edges[b + 1];
        float hi  = edges[b + 2];
        for (int k = 0; k < N_BINS; ++k) {
            float bk = binBarks[k];
            float w  = 0.0f;
            if (bk >= lo && bk <= ctr)
                w = (bk - lo) / (ctr - lo + 1e-9f);
            else if (bk > ctr && bk <= hi)
                w = (hi - bk) / (hi - ctr + 1e-9f);
            m_filterbank[b][k] = (w > 0.0f) ? w : 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// STFT
// ---------------------------------------------------------------------------

void DSP::stft(const FrameF& pcm, BinsC& bins) const
{
    // Apply Hann window and zero-pad to N_FFT
    std::array<float, N_FFT> padded{};
    for (int i = 0; i < FRAME_SIZE; ++i) {
        padded[i] = pcm[i] * m_hannWindow[i];
    }

    kiss_fftr(m_fftPlan,
              padded.data(),
              reinterpret_cast<kiss_fft_cpx*>(bins.data()));
}

// ---------------------------------------------------------------------------
// ISTFT
// ---------------------------------------------------------------------------

void DSP::istft(const BinsC& bins, FrameF& pcm) const
{
    std::array<float, N_FFT> out{};
    kiss_fftri(m_ifftPlan,
               reinterpret_cast<const kiss_fft_cpx*>(bins.data()),
               out.data());

    // Normalise and window
    for (int i = 0; i < FRAME_SIZE; ++i) {
        pcm[i] = out[i] * m_binNorm[0] * m_hannWindow[i];
    }
}

// ---------------------------------------------------------------------------
// Feature extraction
// ---------------------------------------------------------------------------

void DSP::extractBandFeatures(const BinsC& bins, BandVec& bands) const
{
    for (int b = 0; b < N_BANDS; ++b) {
        float energy = 0.0f;
        for (int k = 0; k < N_BINS; ++k) {
            float re  = bins[k].r;
            float im  = bins[k].i;
            float mag = std::sqrt(re * re + im * im);
            energy   += mag * mag * m_filterbank[b][k];
        }
        // log-compress (matches Python's np.log1p)
        bands[b] = std::log1p(energy);
    }
}

// ---------------------------------------------------------------------------
// Gain application
// ---------------------------------------------------------------------------

void DSP::applyGains(BinsC& bins, const BandVec& gains) const
{
    // Per-bin gain = weighted sum of band gains via transpose filterbank
    for (int k = 0; k < N_BINS; ++k) {
        float binGain = 0.0f;
        for (int b = 0; b < N_BANDS; ++b) {
            binGain += m_filterbank[b][k] * gains[b];
        }
        // Clamp
        binGain = std::max(0.0f, std::min(1.0f, binGain));
        bins[k].r *= binGain;
        bins[k].i *= binGain;
    }
}

// ---------------------------------------------------------------------------
// Pitch estimation
// ---------------------------------------------------------------------------

float DSP::estimatePitch(const FrameF& pcm) const
{
    // Simple normalised autocorrelation
    // Lag corresponding to 50 Hz (min pitch) and 500 Hz (max pitch)
    int lagMin = SAMPLE_RATE / 500;
    int lagMax = std::min(SAMPLE_RATE / 50, FRAME_SIZE - 1);

    // Remove DC
    std::array<float, FRAME_SIZE> frame{};
    float mean = 0.0f;
    for (int i = 0; i < FRAME_SIZE; ++i) mean += pcm[i];
    mean /= FRAME_SIZE;
    for (int i = 0; i < FRAME_SIZE; ++i) frame[i] = pcm[i] - mean;

    float energy = 0.0f;
    for (int i = 0; i < FRAME_SIZE; ++i) energy += frame[i] * frame[i];
    energy += 1e-9f;

    float bestCorr = 0.0f;
    for (int lag = lagMin; lag <= lagMax; ++lag) {
        float corr = 0.0f;
        int   n    = FRAME_SIZE - lag;
        for (int i = 0; i < n; ++i) {
            corr += frame[i] * frame[i + lag];
        }
        corr /= energy;
        if (corr > bestCorr) bestCorr = corr;
    }
    return std::max(0.0f, std::min(1.0f, bestCorr));
}

} // namespace dsp
