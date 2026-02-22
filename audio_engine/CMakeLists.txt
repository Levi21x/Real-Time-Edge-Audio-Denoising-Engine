cmake_minimum_required(VERSION 3.22)
project(ai_audio_engine VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(BUILD_STANDALONE  "Build a standalone CLI test executable" ON)
option(BUILD_PYBIND      "Build the Python extension module"      ON)

# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------

# ---- PortAudio ----
# Set PORTAUDIO_ROOT if not in default search paths:
#   cmake -DPORTAUDIO_ROOT=C:/portaudio ...
find_path(PORTAUDIO_INCLUDE_DIR portaudio.h
    HINTS ${PORTAUDIO_ROOT}/include
    PATH_SUFFIXES portaudio)
find_library(PORTAUDIO_LIB
    NAMES portaudio portaudio_x64 portaudio_static
    HINTS ${PORTAUDIO_ROOT}/lib ${PORTAUDIO_ROOT}/lib/x64)
if (NOT PORTAUDIO_INCLUDE_DIR OR NOT PORTAUDIO_LIB)
    message(FATAL_ERROR
        "PortAudio not found. Set -DPORTAUDIO_ROOT=<path> or install via vcpkg:\n"
        "  vcpkg install portaudio:x64-windows")
endif()
message(STATUS "PortAudio: ${PORTAUDIO_LIB}")

# ---- KissFFT (header-only + 2 source files bundled in many distros) ----
# We ship a minimal KissFFT fetch via CMake FetchContent as fallback.
find_path(KISSFFT_INCLUDE_DIR kiss_fft.h
    HINTS ${KISSFFT_ROOT}/include ${KISSFFT_ROOT})
if (NOT KISSFFT_INCLUDE_DIR)
    include(FetchContent)
    FetchContent_Declare(
        kissfft
        GIT_REPOSITORY https://github.com/mborgerding/kissfft.git
        GIT_TAG        131.1.0
    )
    # Disable KissFFT's own build system (avoids libpng etc.)
    set(KISSFFT_TEST OFF CACHE BOOL "" FORCE)
    set(KISSFFT_TOOLS OFF CACHE BOOL "" FORCE)
    set(KISSFFT_STATIC ON CACHE BOOL "" FORCE)
    FetchContent_Populate(kissfft)
    set(KISSFFT_INCLUDE_DIR ${kissfft_SOURCE_DIR} CACHE PATH "" FORCE)
    message(STATUS "KissFFT: fetched from GitHub")
else()
    message(STATUS "KissFFT: ${KISSFFT_INCLUDE_DIR}")
endif()

# Collect KissFFT sources from the resolved directory (works for both fresh and cached builds)
if (EXISTS "${KISSFFT_INCLUDE_DIR}/kiss_fftr.c")
    set(KISSFFT_SOURCES
        ${KISSFFT_INCLUDE_DIR}/kiss_fft.c
        ${KISSFFT_INCLUDE_DIR}/kiss_fftr.c)
else()
    file(GLOB KISSFFT_SOURCES
        ${KISSFFT_INCLUDE_DIR}/kiss_fft.c
        ${KISSFFT_INCLUDE_DIR}/tools/kiss_fftr.c)
endif()
if (NOT KISSFFT_SOURCES)
    message(FATAL_ERROR "Could not find KissFFT source files in: ${KISSFFT_INCLUDE_DIR}")
endif()
message(STATUS "KissFFT sources: ${KISSFFT_SOURCES}")

# ---- ONNX Runtime ----
# Download from https://github.com/microsoft/onnxruntime/releases
# Set -DONNXRUNTIME_ROOT=<path unzipped release>
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
    HINTS
        ${ONNXRUNTIME_ROOT}/include
        ${ONNXRUNTIME_ROOT}/include/onnxruntime
        $ENV{ONNXRUNTIME_ROOT}/include)
find_library(ONNXRUNTIME_LIB
    NAMES onnxruntime
    HINTS
        ${ONNXRUNTIME_ROOT}/lib
        ${ONNXRUNTIME_ROOT}/lib/x64
        $ENV{ONNXRUNTIME_ROOT}/lib)
if (NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIB)
    message(FATAL_ERROR
        "ONNX Runtime not found.\n"
        "Download from https://github.com/microsoft/onnxruntime/releases\n"
        "Set -DONNXRUNTIME_ROOT=<extracted directory>")
endif()
message(STATUS "ONNX Runtime: ${ONNXRUNTIME_LIB}")

# ---------------------------------------------------------------------------
# Core library (shared between standalone + pybind target)
# ---------------------------------------------------------------------------
set(ENGINE_SOURCES
    src/dsp.cpp
    src/inference_engine.cpp
    src/audio_engine.cpp
    ${KISSFFT_SOURCES}
)

add_library(engine_core STATIC ${ENGINE_SOURCES})

target_include_directories(engine_core PUBLIC
    include
    ${PORTAUDIO_INCLUDE_DIR}
    ${KISSFFT_INCLUDE_DIR}
    ${KISSFFT_INCLUDE_DIR}/tools
    ${ONNXRUNTIME_INCLUDE_DIR}
)

target_link_libraries(engine_core PUBLIC
    ${PORTAUDIO_LIB}
    ${ONNXRUNTIME_LIB}
)

# Windows system libraries required by PortAudio (WinMM, WASAPI, DSound, etc.)
if (WIN32)
    target_link_libraries(engine_core PUBLIC
        winmm dsound ole32 oleaut32 uuid ksuser setupapi
    )
endif()

if (MSVC)
    target_compile_options(engine_core PRIVATE /O2 /W3)
else()
    target_compile_options(engine_core PRIVATE -O3 -Wall -Wextra)
endif()

# ---------------------------------------------------------------------------
# Standalone executable (Testing Checkpoint 3)
# ---------------------------------------------------------------------------
if (BUILD_STANDALONE)
    add_executable(audio_engine_cli src/main.cpp)
    target_link_libraries(audio_engine_cli PRIVATE engine_core)
    message(STATUS "Standalone CLI target: audio_engine_cli")
endif()

# ---------------------------------------------------------------------------
# PyBind11 Python module
# ---------------------------------------------------------------------------
if (BUILD_PYBIND)
    # Find Python 3 first so pybind11 picks it up
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development)

    # PyBind11 via FetchContent (or system install)
    find_package(pybind11 CONFIG QUIET)
    if (NOT pybind11_FOUND)
        include(FetchContent)
        FetchContent_Declare(
            pybind11
            GIT_REPOSITORY https://github.com/pybind/pybind11.git
            GIT_TAG        v2.11.1
        )
        FetchContent_MakeAvailable(pybind11)
    endif()

    pybind11_add_module(ai_audio_engine src/pybind_module.cpp)
    target_link_libraries(ai_audio_engine PRIVATE engine_core)
    message(STATUS "Python module target: ai_audio_engine")
endif()

# ---------------------------------------------------------------------------
# Install
# ---------------------------------------------------------------------------
install(TARGETS audio_engine_cli DESTINATION bin)
if (BUILD_PYBIND)
    install(TARGETS ai_audio_engine DESTINATION python)
endif()
