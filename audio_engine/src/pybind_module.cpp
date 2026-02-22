/*
 * pybind_module.cpp
 * -----------------
 * Exposes the C++ AudioEngine to Python as `ai_audio_engine`.
 *
 * After building with CMake:
 *   import ai_audio_engine
 *
 *   eng = ai_audio_engine.AudioEngine("denoiser.onnx")
 *   devices = eng.list_devices()       # list[dict]
 *   eng.set_input_device(1)
 *   eng.set_output_device(2)
 *   eng.start()
 *   #  ...
 *   rms_in  = eng.get_input_rms()
 *   rms_out = eng.get_output_rms()
 *   eng.set_bypass(True)
 *   eng.stop()
 *
 * The Python backend_server.py imports this module and bridges it to
 * the Tauri frontend via WebSocket.
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/functional.h>

#include "audio_engine.h"

namespace py = pybind11;
using engine::AudioEngine;
using engine::DeviceInfo;

// ---------------------------------------------------------------------------
// Trampoline helpers
// ---------------------------------------------------------------------------

static py::dict deviceInfoToDict(const DeviceInfo& d)
{
    py::dict result;
    result["index"]               = d.index;
    result["name"]                = d.name;
    result["max_input_channels"]  = d.maxInputChannels;
    result["max_output_channels"] = d.maxOutputChannels;
    result["default_sample_rate"] = d.defaultSampleRate;
    return result;
}

// ---------------------------------------------------------------------------
// Module definition
// ---------------------------------------------------------------------------

PYBIND11_MODULE(ai_audio_engine, m)
{
    m.doc() = "Real-Time Edge Audio Denoising Engine — C++ backend";

    py::class_<AudioEngine>(m, "AudioEngine")
        .def(py::init<const std::string&, bool>(),
             py::arg("model_path"),
             py::arg("use_cuda") = false,
             "Create the audio engine.\n\n"
             "Parameters\n"
             "----------\n"
             "model_path : str   Path to the .onnx denoiser model\n"
             "use_cuda   : bool  Attempt CUDA inference (default False)")

        // ----- Device management -----
        .def("list_devices", [](const AudioEngine& self) {
                py::list out;
                for (const auto& d : self.listDevices())
                    out.append(deviceInfoToDict(d));
                return out;
             },
             "Return a list of dicts describing every available audio device.")

        .def("set_input_device",  &AudioEngine::setInputDevice,  py::arg("device_index"))
        .def("set_output_device", &AudioEngine::setOutputDevice, py::arg("device_index"))

        // ----- Lifecycle -----
        .def("start",      &AudioEngine::start,     "Open PortAudio stream and begin processing.")
        .def("stop",       &AudioEngine::stop,      "Stop and close the audio stream.")
        .def("is_running", &AudioEngine::isRunning, "Returns True while the stream is active.")

        // ----- Controls -----
        .def("set_bypass", &AudioEngine::setBypass, py::arg("bypass"),
             "When True, audio passes through unprocessed (useful for A/B testing).")

        // ----- Metering -----
        .def("get_input_rms",  &AudioEngine::getInputRMS,
             "RMS level of the raw microphone input ∈ [0, 1].")
        .def("get_output_rms", &AudioEngine::getOutputRMS,
             "RMS level of the cleaned output ∈ [0, 1].")

        // ----- Volume callback (for real-time waveform in GUI) -----
        .def("set_volume_callback",
             [](AudioEngine& self, py::object callback) {
                 self.setVolumeCallback(
                     [callback](float inRms, float outRms) {
                         // Re-acquire GIL before calling Python
                         py::gil_scoped_acquire gil;
                         try {
                             callback(inRms, outRms);
                         } catch (const py::error_already_set& e) {
                             /* swallow; audio thread must not throw */
                         }
                     });
             },
             py::arg("callback"),
             "Register a Python callable(input_rms: float, output_rms: float).\n"
             "Called from the audio thread on every buffer — keep it fast.");
}
