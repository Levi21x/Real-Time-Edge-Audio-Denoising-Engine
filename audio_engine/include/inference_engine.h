#pragma once
/*
 * inference_engine.h
 * ------------------
 * Wraps the ONNX Runtime session for the GRU denoising model.
 *
 * The model accepts one frame at a time:
 *   Inputs  : "x"    (1, 1, 23)    — 22 band log-energies + 1 pitch
 *             "h_in" (3, 1, 64)    — GRU hidden state
 *   Outputs : "gains"  (1, 1, 22)  — per-band gain ∈ (0, 1)
 *             "h_out"  (3, 1, 64)  — updated hidden state
 *
 * Thread-safety: NOT thread-safe. Designed for use on the audio callback
 *                thread only — hidden state must be continuous per stream.
 */

#include "dsp.h"
#include <string>
#include <vector>
#include <memory>
#include <array>

// ONNX Runtime C++ API (via SAL compat shim for MinGW/GCC)
#include "ort_sal_compat.h"

namespace inference {

static constexpr int INPUT_DIM   = 23;   // 22 bands + 1 pitch
static constexpr int OUTPUT_DIM  = 22;   // per-band gains
static constexpr int NUM_LAYERS  = 3;    // must match trained model
static constexpr int HIDDEN_SIZE = 64;   // must match trained model

class InferenceEngine {
public:
    /**
     * @param model_path  Absolute path to the .onnx model file.
     * @param use_cuda    If true, attempt to use CUDA Execution Provider.
     */
    explicit InferenceEngine(const std::string& model_path, bool use_cuda = false);

    ~InferenceEngine() = default;

    // Non-copyable
    InferenceEngine(const InferenceEngine&)            = delete;
    InferenceEngine& operator=(const InferenceEngine&) = delete;

    /**
     * Run inference for a single audio frame.
     *
     * @param features  Input feature vector (INPUT_DIM = 23 values)
     * @param gains     Output gain vector   (OUTPUT_DIM = 22 values)
     *
     * The GRU hidden state is stored internally and updated automatically.
     */
    void infer(const std::array<float, INPUT_DIM>&  features,
                     std::array<float, OUTPUT_DIM>& gains);

    /** Reset the GRU hidden state (e.g., when stream restarts). */
    void resetHiddenState();

    /** Returns true if the CUDA EP was successfully loaded. */
    bool isUsingCUDA() const { return m_useCUDA; }

private:
    Ort::Env                   m_env;
    Ort::SessionOptions        m_sessionOptions;
    std::unique_ptr<Ort::Session> m_session;
    Ort::AllocatorWithDefaultOptions m_allocator;
    Ort::MemoryInfo            m_memoryInfo;

    // Persistent hidden state buffer [num_layers * 1 * hidden_size]
    static constexpr int HIDDEN_FLAT = NUM_LAYERS * HIDDEN_SIZE;
    std::array<float, HIDDEN_FLAT> m_hiddenState{};

    // Input / output name storage (owned C-strings)
    std::vector<std::string>       m_inputNames;
    std::vector<std::string>       m_outputNames;
    std::vector<const char*>       m_inputNamePtrs;
    std::vector<const char*>       m_outputNamePtrs;

    bool m_useCUDA = false;

    void cacheIONames();
};

} // namespace inference
