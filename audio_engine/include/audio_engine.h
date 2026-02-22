#pragma once
/*
 * audio_engine.h
 * --------------
 * High-level orchestrator that ties together:
 *   PortAudio stream → DSP (STFT) → InferenceEngine (GRU) → DSP (iSTFT) → output
 *
 * Public API (also exposed to Python via pybind_module.cpp):
 *
 *   AudioEngine engine("path/to/denoiser.onnx");
 *   engine.listDevices();          // prints available devices
 *   engine.setInputDevice(idx);    // select physical mic
 *   engine.setOutputDevice(idx);   // select virtual cable / headphones
 *   engine.start();
 *   // ... audio flows ...
 *   engine.stop();
 *
 *   // Real-time monitoring
 *   float rms = engine.getInputRMS();    // raw mic level
 *   float outRms = engine.getOutputRMS(); // cleaned output level
 *
 *   // Bypass (pass-through without denoising)
 *   engine.setBypass(true);
 *
 * Thread-safety: start/stop/setters are NOT safe to call from the audio
 *                callback thread. Call them from the GUI/main thread only.
 */

#include "dsp.h"
#include "inference_engine.h"

#include <portaudio.h>
#include <string>
#include <vector>
#include <atomic>
#include <memory>
#include <functional>
#include <mutex>
#include <array>

namespace engine {

struct DeviceInfo {
    int         index;
    std::string name;
    int         maxInputChannels;
    int         maxOutputChannels;
    double      defaultSampleRate;
};

// Callback type for forwarding waveform data to the GUI
// volume: RMS ∈ [0, 1]
using VolumeCallback = std::function<void(float inputRms, float outputRms)>;

class AudioEngine {
public:
    /**
     * @param modelPath   Path to the .onnx denoiser model.
     * @param useCUDA     Pass true to attempt CUDA inference.
     */
    explicit AudioEngine(const std::string& modelPath, bool useCUDA = false);
    ~AudioEngine();

    // Non-copyable
    AudioEngine(const AudioEngine&)            = delete;
    AudioEngine& operator=(const AudioEngine&) = delete;

    // -----------------------------------------------------------------------
    // Device enumeration
    // -----------------------------------------------------------------------
    std::vector<DeviceInfo> listDevices() const;
    void printDevices() const;

    // -----------------------------------------------------------------------
    // Configuration (call before start())
    // -----------------------------------------------------------------------
    void setInputDevice(int deviceIndex);
    void setOutputDevice(int deviceIndex);
    void setBypass(bool bypass) { m_bypass.store(bypass); }

    // -----------------------------------------------------------------------
    // Lifecycle
    // -----------------------------------------------------------------------
    void start();
    void stop();
    bool isRunning() const { return m_running.load(); }

    // -----------------------------------------------------------------------
    // Real-time metering
    // -----------------------------------------------------------------------
    float getInputRMS()  const { return m_inputRms.load();  }
    float getOutputRMS() const { return m_outputRms.load(); }

    // -----------------------------------------------------------------------
    // Optional callback for streaming volume data to the GUI
    // -----------------------------------------------------------------------
    void setVolumeCallback(VolumeCallback cb) {
        std::lock_guard<std::mutex> lock(m_callbackMutex);
        m_volumeCallback = std::move(cb);
    }

private:
    // PortAudio callback (static — dispatches to processAudio)
    static int paCallback(
        const void* inputBuffer,
        void*       outputBuffer,
        unsigned long framesPerBuffer,
        const PaStreamCallbackTimeInfo* timeInfo,
        PaStreamCallbackFlags statusFlags,
        void* userData);

    /**
     * Core per-frame processing: called from paCallback on the audio thread.
     * Must execute faster than HOP_SIZE/SAMPLE_RATE ≈ 5 ms.
     */
    void processAudio(
        const float* input,
        float*       output,
        unsigned long frames);

    // ------------------------------------------------------------------
    // Members
    // ------------------------------------------------------------------
    std::string                           m_modelPath;
    bool                                  m_useCUDA;

    std::unique_ptr<dsp::DSP>             m_dsp;
    std::unique_ptr<inference::InferenceEngine> m_inferEngine;

    PaStream*                             m_stream    = nullptr;
    int                                   m_inputDev  = -1;
    int                                   m_outputDev = -1;

    std::atomic<bool>                     m_running{false};
    std::atomic<bool>                     m_bypass{false};

    // RMS meters updated every callback
    std::atomic<float>                    m_inputRms{0.0f};
    std::atomic<float>                    m_outputRms{0.0f};

    // Overlap-add state
    dsp::FrameF                           m_overlapBuf{};  // previous half-frame
    dsp::FrameF                           m_inputFifo{};   // accumulation buffer
    int                                   m_fifoFill = 0;

    // Volume callback (mutex-protected for GUI ↔ audio thread handoff)
    VolumeCallback                        m_volumeCallback;
    std::mutex                            m_callbackMutex;

    static float computeRMS(const float* buf, int n);
    void initPortAudio();
};

} // namespace engine
