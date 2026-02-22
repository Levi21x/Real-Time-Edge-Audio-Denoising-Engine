/*
 * inference_engine.cpp
 * --------------------
 * ONNX Runtime wrapper for the GRU denoising model.
 */

#include "inference_engine.h"

#include <stdexcept>
#include <iostream>
#include <cstring>

namespace inference {

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

InferenceEngine::InferenceEngine(const std::string& model_path, bool use_cuda)
    : m_env(ORT_LOGGING_LEVEL_WARNING, "DenoisingEngine"),
      m_memoryInfo(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault))
{
    m_sessionOptions.SetIntraOpNumThreads(1);   // audio thread is single-threaded
    m_sessionOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    // CUDA execution provider
    if (use_cuda) {
        try {
            OrtCUDAProviderOptions cudaOptions{};
            cudaOptions.device_id = 0;
            m_sessionOptions.AppendExecutionProvider_CUDA(cudaOptions);
            m_useCUDA = true;
            std::cout << "[InferenceEngine] Using CUDA Execution Provider\n";
        } catch (const Ort::Exception& e) {
            std::cerr << "[InferenceEngine] CUDA EP unavailable (" << e.what()
                      << "). Falling back to CPU.\n";
            m_useCUDA = false;
        }
    }

    // Load the ONNX model
#ifdef _WIN32
    // ONNX Runtime on Windows requires a wchar_t path
    std::wstring wpath(model_path.begin(), model_path.end());
    m_session = std::make_unique<Ort::Session>(m_env, wpath.c_str(), m_sessionOptions);
#else
    m_session = std::make_unique<Ort::Session>(m_env, model_path.c_str(), m_sessionOptions);
#endif

    cacheIONames();
    resetHiddenState();

    std::cout << "[InferenceEngine] Model loaded: " << model_path
              << "  |  " << (m_useCUDA ? "CUDA" : "CPU") << "\n";
}

// ---------------------------------------------------------------------------
// Cache input/output names
// ---------------------------------------------------------------------------

void InferenceEngine::cacheIONames()
{
    size_t numInputs  = m_session->GetInputCount();
    size_t numOutputs = m_session->GetOutputCount();

    m_inputNames.resize(numInputs);
    m_outputNames.resize(numOutputs);

    for (size_t i = 0; i < numInputs; ++i) {
        auto namePtr      = m_session->GetInputNameAllocated(i, m_allocator);
        m_inputNames[i]   = std::string(namePtr.get());
    }
    for (size_t i = 0; i < numOutputs; ++i) {
        auto namePtr       = m_session->GetOutputNameAllocated(i, m_allocator);
        m_outputNames[i]   = std::string(namePtr.get());
    }

    m_inputNamePtrs.resize(numInputs);
    m_outputNamePtrs.resize(numOutputs);
    for (size_t i = 0; i < numInputs;  ++i) m_inputNamePtrs[i]  = m_inputNames[i].c_str();
    for (size_t i = 0; i < numOutputs; ++i) m_outputNamePtrs[i] = m_outputNames[i].c_str();
}

// ---------------------------------------------------------------------------
// Hidden state management
// ---------------------------------------------------------------------------

void InferenceEngine::resetHiddenState()
{
    m_hiddenState.fill(0.0f);
}

// ---------------------------------------------------------------------------
// Single-frame inference
// ---------------------------------------------------------------------------

void InferenceEngine::infer(
    const std::array<float, INPUT_DIM>& features,
          std::array<float, OUTPUT_DIM>& gains)
{
    // ---- Build input tensors ----

    // x: shape (1, 1, INPUT_DIM)
    std::array<int64_t, 3> xShape  = {1, 1, INPUT_DIM};

    // h_in: shape (NUM_LAYERS, 1, HIDDEN_SIZE)
    std::array<int64_t, 3> hShape  = {NUM_LAYERS, 1, HIDDEN_SIZE};

    const float* xData = features.data();
    const float* hData = m_hiddenState.data();

    auto xTensor = Ort::Value::CreateTensor<float>(
        m_memoryInfo,
        const_cast<float*>(xData), INPUT_DIM,
        xShape.data(), xShape.size());

    auto hTensor = Ort::Value::CreateTensor<float>(
        m_memoryInfo,
        const_cast<float*>(hData), HIDDEN_FLAT,
        hShape.data(), hShape.size());

    std::vector<Ort::Value> inputTensors;
    inputTensors.push_back(std::move(xTensor));
    inputTensors.push_back(std::move(hTensor));

    // ---- Run inference ----
    auto outputTensors = m_session->Run(
        Ort::RunOptions{nullptr},
        m_inputNamePtrs.data(),  inputTensors.data(),  inputTensors.size(),
        m_outputNamePtrs.data(), m_outputNamePtrs.size());

    // ---- Read outputs ----
    // gains: (1, 1, OUTPUT_DIM)
    const float* gainsData = outputTensors[0].GetTensorMutableData<float>();
    for (int i = 0; i < OUTPUT_DIM; ++i) {
        gains[i] = gainsData[i];
    }

    // h_out: (NUM_LAYERS, 1, HIDDEN_SIZE)
    const float* hOutData = outputTensors[1].GetTensorMutableData<float>();
    std::memcpy(m_hiddenState.data(), hOutData, HIDDEN_FLAT * sizeof(float));
}

} // namespace inference
