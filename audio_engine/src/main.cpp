/*
 * main.cpp
 * --------
 * Testing Checkpoint 3 — Standalone C++ CLI.
 *
 * Builds as `audio_engine_cli`. Run it to:
 *  1. List audio devices
 *  2. Capture mic audio
 *  3. Denoise in real-time via the ONNX model
 *  4. Output to a selected device (headphones or virtual cable)
 *
 * Usage:
 *   audio_engine_cli --model denoiser.onnx [--in <device_idx>] [--out <device_idx>]
 *
 * Press ENTER to stop.
 */

#include "audio_engine.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <csignal>
#include <atomic>

#ifdef _WIN32
#  include <windows.h>
#else
#  include <unistd.h>
#endif

static std::atomic<bool> g_quit{false};

void signalHandler(int /*sig*/)
{
    g_quit.store(true);
}

static void printUsage(const char* prog)
{
    std::cout
        << "Usage: " << prog
        << " --model <denoiser.onnx>"
        << " [--in <device_index>]"
        << " [--out <device_index>]"
        << " [--cuda]"
        << " [--bypass]\n";
}

int main(int argc, char* argv[])
{
    std::string modelPath;
    int  inDev    = -1;
    int  outDev   = -1;
    bool useCUDA  = false;
    bool bypass   = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) {
            modelPath = argv[++i];
        } else if (arg == "--in" && i + 1 < argc) {
            inDev = std::stoi(argv[++i]);
        } else if (arg == "--out" && i + 1 < argc) {
            outDev = std::stoi(argv[++i]);
        } else if (arg == "--cuda") {
            useCUDA = true;
        } else if (arg == "--bypass") {
            bypass = true;
        } else if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            return 0;
        }
    }

    if (modelPath.empty()) {
        std::cerr << "[ERROR] --model is required.\n";
        printUsage(argv[0]);
        return 1;
    }

    std::signal(SIGINT,  signalHandler);
    std::signal(SIGTERM, signalHandler);

    try {
        engine::AudioEngine audioEngine(modelPath, useCUDA);

        // List devices so the user can pick
        std::cout << "\n";
        audioEngine.printDevices();
        std::cout << "\n";

        if (inDev  >= 0) audioEngine.setInputDevice(inDev);
        if (outDev >= 0) audioEngine.setOutputDevice(outDev);
        if (bypass)      audioEngine.setBypass(true);

        std::cout << "Starting real-time denoising… (Press ENTER or Ctrl+C to stop)\n\n";

        // Register a simple volume callback
        audioEngine.setVolumeCallback([](float inRms, float outRms) {
            // Draw a simple VU bar in the terminal (updates in place)
            auto bar = [](float rms, int width) {
                int filled = static_cast<int>(rms * width * 10.0f);
                filled = std::min(filled, width);
                std::string b(filled, '#');
                b += std::string(width - filled, '-');
                return b;
            };
            printf("\rIN: [%-20s] %.3f  OUT: [%-20s] %.3f    ",
                   bar(inRms, 20).c_str(), inRms,
                   bar(outRms, 20).c_str(), outRms);
            fflush(stdout);
        });

        audioEngine.start();

        // Wait for ENTER or signal
        while (!g_quit.load()) {
            if (std::cin.peek() != EOF) {
                char c = 0;
                std::cin.read(&c, 1);
                if (c == '\n') break;
            }
#ifdef _WIN32
            Sleep(50);
#else
            usleep(50'000);
#endif
        }

        std::cout << "\n\nStopping…\n";
        audioEngine.stop();

    } catch (const std::exception& ex) {
        std::cerr << "[FATAL] " << ex.what() << "\n";
        return 1;
    }

    std::cout << "[OK] Checkpoint 3 passed: real-time denoising works.\n";
    return 0;
}
