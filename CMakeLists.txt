cmake_minimum_required(VERSION 3.18)
project(lmflow_whisper VERSION 0.7.2 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(lmflow CONFIG REQUIRED)
find_package(Threads REQUIRED)

# Locate or fetch whisper.cpp (pinned to v1.9.6 by default).
set(WHISPER_SOURCE_DIR "" CACHE PATH "Path to an existing whisper.cpp source checkout (skips FetchContent download)")
set(WHISPER_GIT_TAG "v1.9.6" CACHE STRING "whisper.cpp release tag fetched when WHISPER_SOURCE_DIR is unset")
option(LMFLOW_WHISPER_ENABLE_METAL "Enable Apple Metal backend in ggml on macOS" OFF)
option(LMFLOW_WHISPER_ENABLE_OPENMP "Enable OpenMP in ggml (whisper n_threads still parallelizes via std::thread)" OFF)

# Force static PIC build of whisper + ggml so the resulting LMFlow plugin is self-contained.
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(WHISPER_SDL2 OFF CACHE BOOL "" FORCE)
set(WHISPER_CURL OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP ${LMFLOW_WHISPER_ENABLE_OPENMP} CACHE BOOL "" FORCE)
set(GGML_CCACHE OFF CACHE BOOL "" FORCE)
if(APPLE)
  set(GGML_METAL ${LMFLOW_WHISPER_ENABLE_METAL} CACHE BOOL "" FORCE)
  set(GGML_METAL_EMBED_LIBRARY ${LMFLOW_WHISPER_ENABLE_METAL} CACHE BOOL "" FORCE)
endif()

if(WHISPER_SOURCE_DIR)
  if(NOT EXISTS "${WHISPER_SOURCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "WHISPER_SOURCE_DIR='${WHISPER_SOURCE_DIR}' does not contain CMakeLists.txt")
  endif()
  set(_whisper_src "${WHISPER_SOURCE_DIR}")
  add_subdirectory("${_whisper_src}" "${CMAKE_CURRENT_BINARY_DIR}/whisper_cpp_build" EXCLUDE_FROM_ALL)
else()
  include(FetchContent)
  FetchContent_Declare(
    whisper_cpp
    URL "https://github.com/ggml-org/whisper.cpp/archive/refs/tags/${WHISPER_GIT_TAG}.tar.gz"
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  FetchContent_GetProperties(whisper_cpp)
  if(NOT whisper_cpp_POPULATED)
    FetchContent_Populate(whisper_cpp)
    add_subdirectory("${whisper_cpp_SOURCE_DIR}" "${whisper_cpp_BINARY_DIR}" EXCLUDE_FROM_ALL)
  endif()
  set(_whisper_src "${whisper_cpp_SOURCE_DIR}")
endif()

# 1. Static registration library (usable for static embedding on mobile/edge targets).
add_library(lmflow_whisper_static STATIC
  src/plugin_static.cc
)
target_include_directories(lmflow_whisper_static PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(lmflow_whisper_static PUBLIC
  lmflow::core_static
  whisper
  Threads::Threads
)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
  target_compile_options(lmflow_whisper_static PRIVATE -Wall -Wextra -Werror)
elseif(MSVC)
  target_compile_definitions(lmflow_whisper_static PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()

# 2. Out-of-tree Plugin ABI v3 dynamic plugin (.so/.dylib/.dll) usable by CLI and Python.
lmflow_add_plugin(lmflow_whisper
  src/plugin.cc
)
target_include_directories(lmflow_whisper PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(lmflow_whisper PRIVATE
  whisper
  Threads::Threads
)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
  target_compile_options(lmflow_whisper PRIVATE -Wall -Wextra -Werror)
elseif(MSVC)
  target_compile_definitions(lmflow_whisper PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
# Seal plugin DSO exports to the 3 Plugin ABI v3 entry points so internal ggml/whisper
# symbols cannot collide when loaded alongside lmflow-llama or other GGML plugins.
if(UNIX AND NOT APPLE)
  target_link_options(lmflow_whisper PRIVATE
    "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/plugin_exports.map"
    "-Wl,--exclude-libs,ALL"
  )
elseif(APPLE)
  target_link_options(lmflow_whisper PRIVATE
    "-Wl,-exported_symbol,_lmflow_kernel_plugin_abi_version"
    "-Wl,-exported_symbol,_lmflow_kernel_plugin_core_abi_version"
    "-Wl,-exported_symbol,_lmflow_kernel_plugin_register"
  )
endif()

include(CTest)
if(BUILD_TESTING)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)

  set(_tiny_model "${_whisper_src}/models/for-tests-ggml-tiny.en.bin")
  set(_silero_model "${_whisper_src}/models/for-tests-silero-v6.2.0-ggml.bin")
  set(_jfk_wav "${_whisper_src}/samples/jfk.wav")

  # 1. Standalone C++ KernelRunner & Graph::Reset() test suite.
  add_executable(whisper_plugin_test tests/whisper_plugin_test.cc)
  target_include_directories(whisper_plugin_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
  )
  target_link_libraries(whisper_plugin_test PRIVATE
    lmflow::kernels
    whisper
    Threads::Threads
  )
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(whisper_plugin_test PRIVATE -Wall -Wextra -Werror)
  elseif(MSVC)
    target_compile_definitions(whisper_plugin_test PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
  endif()
  add_test(
    NAME whisper_plugin_test
    COMMAND whisper_plugin_test "${_tiny_model}" "${_silero_model}" "${_jfk_wav}"
  )

  # 2. CLI contract probing and end-to-end streaming YAML + --trace/--diag-dot + on_error:skip smoke test.
  if(TARGET lmflow::cli)
    add_test(
      NAME cli_whisper_contracts
      COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_smoke.py"
        contracts
        "$<TARGET_FILE:lmflow::cli>"
        "$<TARGET_FILE_DIR:lmflow_whisper>"
    )

    add_test(
      NAME cli_whisper_pipeline_smoke
      COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_smoke.py"
        pipeline
        "$<TARGET_FILE:lmflow::cli>"
        "$<TARGET_FILE_DIR:lmflow_whisper>"
        "${CMAKE_CURRENT_SOURCE_DIR}/pipelines/streaming_transcribe.yaml"
        "${_jfk_wav}"
        "${_tiny_model}"
        "${_silero_model}"
        "${CMAKE_CURRENT_BINARY_DIR}/cli_smoke_out"
    )
  endif()
endif()
