/*
 * audio_engine.cpp
 * ----------------
 * AudioEngine implementation: PortAudio → DSP → ONNX → DSP → output.
 */

#include "audio_engine.h"

#include <portaudio.h>
#include <iostream>
#include <stdexcept>
#include <cmath>
#include <cstring>
#include <algorithm>

namespace engine {

// ---------------------------------------------------------------------------
// Constructor / Destructor
// ---------------------------------------------------------------------------

AudioEngine::AudioEngine(const std::string& modelPath, bool useCUDA)
    : m_modelPath(modelPath), m_useCUDA(useCUDA)
{
    initPortAudio();
    m_dsp         = std::make_unique<dsp::DSP>();
    m_inferEngine = std::make_unique<inference::InferenceEngine>(modelPath, useCUDA);
    m_overlapBuf.fill(0.0f);
    m_inputFifo.fill(0.0f);
    std::cout << "[AudioEngine] Initialised.\n";
}

AudioEngine::~AudioEngine()
{
    stop();
    Pa_Terminate();
}

// ---------------------------------------------------------------------------
// PortAudio init
// ---------------------------------------------------------------------------

void AudioEngine::initPortAudio()
{
    PaError err = Pa_Initialize();
    if (err != paNoError) {
        throw std::runtime_error(
            std::string("PortAudio init failed: ") + Pa_GetErrorText(err));
    }
}

// ---------------------------------------------------------------------------
// Device enumeration
// ---------------------------------------------------------------------------

std::vector<DeviceInfo> AudioEngine::listDevices() const
{
    std::vector<DeviceInfo> devices;
    int count = Pa_GetDeviceCount();
    for (int i = 0; i < count; ++i) {
        const PaDeviceInfo* info = Pa_GetDeviceInfo(i);
        if (!info) continue;
        DeviceInfo d;
        d.index               = i;
        d.name                = info->name;
        d.maxInputChannels    = info->maxInputChannels;
        d.maxOutputChannels   = info->maxOutputChannels;
        d.defaultSampleRate   = info->defaultSampleRate;
        devices.push_back(d);
    }
    return devices;
}

void AudioEngine::printDevices() const
{
    auto devices = listDevices();
    std::cout << "╔══════════════════════════════════════════════════╗\n";
    std::cout << "║              Available Audio Devices             ║\n";
    std::cout << "╠══════════════════════════════════════════════════╣\n";
    for (const auto& d : devices) {
        std::cout << "║  [" << d.index << "] " << d.name << "\n";
        std::cout << "║      In: "  << d.maxInputChannels
                  << "  Out: " << d.maxOutputChannels
                  << "  SR: "  << static_cast<int>(d.defaultSampleRate) << " Hz\n";
    }
    std::cout << "╚══════════════════════════════════════════════════╝\n";
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

void AudioEngine::setInputDevice(int deviceIndex)
{
    if (m_running) throw std::runtime_error("Cannot change device while running.");
    m_inputDev = deviceIndex;
}

void AudioEngine::setOutputDevice(int deviceIndex)
{
    if (m_running) throw std::runtime_error("Cannot change device while running.");
    m_outputDev = deviceIndex;
}

// ---------------------------------------------------------------------------
// Start / Stop
// ---------------------------------------------------------------------------

void AudioEngine::start()
{
    if (m_running) return;

    int inDev  = (m_inputDev  >= 0) ? m_inputDev  : Pa_GetDefaultInputDevice();
    int outDev = (m_outputDev >= 0) ? m_outputDev : Pa_GetDefaultOutputDevice();

    if (inDev == paNoDevice)
        throw std::runtime_error("No input device available.");
    if (outDev == paNoDevice)
        throw std::runtime_error("No output device available.");

    PaStreamParameters inParams{};
    inParams.device                    = inDev;
    inParams.channelCount              = 1;
    inParams.sampleFormat              = paFloat32;
    inParams.suggestedLatency          = Pa_GetDeviceInfo(inDev)->defaultLowInputLatency;
    inParams.hostApiSpecificStreamInfo = nullptr;

    PaStreamParameters outParams{};
    outParams.device                    = outDev;
    outParams.channelCount              = 1;
    outParams.sampleFormat              = paFloat32;
    outParams.suggestedLatency          = Pa_GetDeviceInfo(outDev)->defaultLowOutputLatency;
    outParams.hostApiSpecificStreamInfo = nullptr;

    PaError err = Pa_OpenStream(
        &m_stream,
        &inParams, &outParams,
        dsp::SAMPLE_RATE,
        dsp::HOP_SIZE,     // frames per callback = hop size (10 ms / 2)
        paClipOff,
        &AudioEngine::paCallback,
        this);

    if (err != paNoError) {
        throw std::runtime_error(
            std::string("Pa_OpenStream failed: ") + Pa_GetErrorText(err));
    }

    m_inferEngine->resetHiddenState();
    m_overlapBuf.fill(0.0f);
    m_inputFifo.fill(0.0f);
    m_fifoFill = 0;

    err = Pa_StartStream(m_stream);
    if (err != paNoError) {
        Pa_CloseStream(m_stream);
        m_stream = nullptr;
        throw std::runtime_error(
            std::string("Pa_StartStream failed: ") + Pa_GetErrorText(err));
    }

    m_running.store(true);

    const PaDeviceInfo* inInfo  = Pa_GetDeviceInfo(inDev);
    const PaDeviceInfo* outInfo = Pa_GetDeviceInfo(outDev);
    std::cout << "[AudioEngine] Stream started.\n"
              << "  Input  : [" << inDev  << "] " << (inInfo  ? inInfo->name  : "?") << "\n"
              << "  Output : [" << outDev << "] " << (outInfo ? outInfo->name : "?") << "\n";
}

void AudioEngine::stop()
{
    if (!m_running) return;
    m_running.store(false);
    if (m_stream) {
        Pa_StopStream(m_stream);
        Pa_CloseStream(m_stream);
        m_stream = nullptr;
    }
    std::cout << "[AudioEngine] Stream stopped.\n";
}

// ---------------------------------------------------------------------------
// PortAudio static callback
// ---------------------------------------------------------------------------

int AudioEngine::paCallback(
    const void*                     inputBuffer,
    void*                           outputBuffer,
    unsigned long                   framesPerBuffer,
    const PaStreamCallbackTimeInfo* /*timeInfo*/,
    PaStreamCallbackFlags           /*statusFlags*/,
    void*                           userData)
{
    AudioEngine* self = static_cast<AudioEngine*>(userData);
    const float* in   = static_cast<const float*>(inputBuffer);
    float*       out  = static_cast<float*>(outputBuffer);
    self->processAudio(in, out, framesPerBuffer);
    return paContinue;
}

// ---------------------------------------------------------------------------
// Core processing loop (runs on audio thread — must be < HOP_TIME ≈ 5 ms)
// ---------------------------------------------------------------------------

void AudioEngine::processAudio(const float* input, float* output, unsigned long frames)
{
    // Update input RMS meter
    m_inputRms.store(computeRMS(input, static_cast<int>(frames)));

    if (m_bypass.load()) {
        // Pass-through
        std::memcpy(output, input, frames * sizeof(float));
        m_outputRms.store(m_inputRms.load());
        return;
    }

    // Accumulate input samples into FIFO
    for (unsigned long s = 0; s < frames; ++s) {
        m_inputFifo[m_fifoFill++] = input[s];

        if (m_fifoFill >= dsp::FRAME_SIZE) {
            // We have a full frame — process it
            dsp::FrameF frame;
            std::memcpy(frame.data(), m_inputFifo.data(), dsp::FRAME_SIZE * sizeof(float));

            // Forward FFT
            dsp::BinsC bins{};
            m_dsp->stft(frame, bins);

            // Feature extraction
            dsp::BandVec features{};
            m_dsp->extractBandFeatures(bins, features);
            float pitch = m_dsp->estimatePitch(frame);

            // Build input feature vector (23 values)
            std::array<float, inference::INPUT_DIM> featureVec{};
            for (int b = 0; b < dsp::N_BANDS; ++b) featureVec[b] = features[b];
            featureVec[dsp::N_BANDS] = pitch;

            // ONNX inference
            std::array<float, inference::OUTPUT_DIM> gains{};
            m_inferEngine->infer(featureVec, gains);

            // Apply gains in frequency domain
            dsp::BandVec gainVec{};
            for (int b = 0; b < dsp::N_BANDS; ++b) gainVec[b] = gains[b];
            m_dsp->applyGains(bins, gainVec);

            // Inverse FFT
            dsp::FrameF cleanFrame{};
            m_dsp->istft(bins, cleanFrame);

            // Overlap-add into output (copy to output buffer handled below)
            for (int i = 0; i < dsp::FRAME_SIZE; ++i) {
                m_overlapBuf[i] += cleanFrame[i];
            }

            // Shift FIFO by HOP_SIZE
            std::memmove(m_inputFifo.data(),
                         m_inputFifo.data() + dsp::HOP_SIZE,
                         (dsp::FRAME_SIZE - dsp::HOP_SIZE) * sizeof(float));
            m_fifoFill -= dsp::HOP_SIZE;
        }
    }

    // Output the first `frames` samples from overlap buffer
    for (unsigned long s = 0; s < frames; ++s) {
        output[s] = std::max(-1.0f, std::min(1.0f, m_overlapBuf[s]));
    }

    // Shift overlap buffer
    std::memmove(m_overlapBuf.data(),
                 m_overlapBuf.data() + frames,
                 (dsp::FRAME_SIZE - frames) * sizeof(float));
    std::memset(m_overlapBuf.data() + dsp::FRAME_SIZE - frames,
                0, frames * sizeof(float));

    // Update output RMS
    m_outputRms.store(computeRMS(output, static_cast<int>(frames)));

    // Fire volume callback if registered
    {
        // trylock — never block the audio thread
        if (m_callbackMutex.try_lock()) {
            if (m_volumeCallback) {
                m_volumeCallback(m_inputRms.load(), m_outputRms.load());
            }
            m_callbackMutex.unlock();
        }
    }
}

// ---------------------------------------------------------------------------
// Utility
// ---------------------------------------------------------------------------

float AudioEngine::computeRMS(const float* buf, int n)
{
    if (n <= 0) return 0.0f;
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += buf[i] * buf[i];
    return std::sqrt(sum / static_cast<float>(n));
}

} // namespace engine
