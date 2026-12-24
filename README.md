# lmflow-whisper

[![Release](https://img.shields.io/github/v/release/lmflow-ai/lmflow-whisper?style=flat-square&color=14b8a6)](https://github.com/lmflow-ai/lmflow-whisper/releases)
[![CI](https://github.com/lmflow-ai/lmflow-whisper/actions/workflows/ci.yml/badge.svg)](https://github.com/lmflow-ai/lmflow-whisper/actions/workflows/ci.yml)
[![ABI](https://img.shields.io/badge/ABI-Core%20v6%20%C2%B7%20Plugin%20v3-0f172a?style=flat-square)](https://github.com/lmflow-ai/lmflow/blob/main/docs/kernel-plugins.md)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square)](LICENSE)

Out-of-tree **Plugin ABI v3** streaming audio AI plugin for [LMFlow](https://github.com/lmflow-ai/lmflow), combining native GGML **Silero VAD** (or zero-model energy VAD) with **[whisper.cpp](https://github.com/ggml-org/whisper.cpp)** speech transcription.

- **Zero ABI changes**: builds directly against any prebuilt **LMFlow `v0.7.0+` SDK** (Core ABI v6 / Plugin ABI v3) via `find_package(lmflow CONFIG REQUIRED)` and `lmflow_add_plugin()`.
- **Two VAD modes**:
  - `mode: gate` — stateful streaming speech segmentation (Silero LSTM state persisted across chunks, trailing speech flushed on `EndRun`, LSTM reset on `Graph::Reset()` without reloading model weights).
  - `mode: annotate` — forwards every audio frame with `vad_confidence` / `vad_speech` metadata for downstream LMFlow `type: route` nodes.
- **Resident weights & parallel decoding**: `WhisperTranscribe` loads the GGML/GGUF model once in `Initialize` (`whisper_init_from_file_with_params_no_state`) and manages a thread-safe `whisper_state*` pool so `max_in_flight > 1` scales across CPU cores and `Graph::Reset()` reuses weights with zero reload overhead.
- **Fault isolation & profiling**: ready-to-run YAML pipelines demonstrate `on_error: skip` corrupt-chunk tolerance, `type: route` conditional routing, `input_queues` bounded backpressure, and `lmflow run --json --trace --diag-dot`.

---

## Exported Kernels (`lmflow kernels --json --contracts`)

| Kernel | Input Ports | Output Ports | Role |
| --- | --- | --- | --- |
| `WavAudioSource` | *(none)* | `0: Buffer` (`F32 [frames, ch]`) | Streams PCM16 / IEEE-Float WAV files in fixed `chunk_ms` slices with optional loop repeat and fault injection |
| `AudioVadGate` | `0: Buffer` (`F32 [frames, ch]`) | `0: Buffer` (`F32 [samples, 1]` @ 16 kHz) | Streaming Silero VAD (GGML) or RMS energy VAD; resamples stereo/arbitrary sample rates to 16 kHz mono |
| `WhisperTranscribe` | `0: Buffer` (`F32 [samples, 1]` @ 16 kHz) | `0: Str` (JSON or plain text) | Loads Whisper GGML/GGUF weights once; emits timestamped transcripts with `whisper.*` metadata & counters |
| `TranscriptSink` | `0: Str` | *(none)* | Writes newline-delimited JSONL/text transcripts to disk (and/or stderr), flushed on `EndRun` |

### Audio Packet Contract (Compatible with Built-in `AudioFileRead` / `AudioCapture`)
All audio kernels follow LMFlow's built-in FFmpeg audio buffer layout:
- `LMFlowBuffer`: `LMFLOW_DTYPE_F32`, CPU memory, 2D shape `[frames, channels]` (interleaved float32 PCM in `[-1.0, 1.0]`).
- Packet timestamp: presentation time in **microseconds** (`int64_t`).
- Metadata keys: `audio.sample_rate` (`i64`), `audio.channels` (`i64`), `audio.sample_format` (`"f32"`).

---

## Key Node Options

### `AudioVadGate`
| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `vad_backend` | `string` | `"auto"` | `"silero"` (GGML Silero VAD via `whisper.cpp`), `"energy"` (RMS VAD), or `"auto"` (`silero` if `vad_model_path` is set) |
| `vad_model_path` | `string` | `""` | Path to GGML Silero VAD weights (required when `vad_backend: silero`) |
| `mode` | `string` | `"gate"` | `"gate"` (emit speech segments) or `"annotate"` (forward every chunk with `vad_confidence` metadata) |
| `threshold` | `f64` | `0.50` | Speech probability threshold in `(0.0, 1.0)` |
| `energy_threshold` | `f64` | `0.015` | RMS energy threshold when `vad_backend: energy` |
| `min_speech_ms` / `min_silence_ms` / `max_speech_ms` | `i64` | `250` / `300` / `15000` | Speech segment segmentation hysteresis bounds |
| `speech_pad_ms` | `i64` | `150` | Pre-roll ring buffer preserved before speech onset |
| `fail_on_corrupt_chunk` | `bool` | `true` | Fail on NaN/Inf/malformed audio packets (pairs with YAML `on_error: skip`) |

### `WhisperTranscribe`
| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `model_path` | `string` | *(required)* | Path to Whisper GGML/GGUF model (e.g. `ggml-tiny.en.bin`, `ggml-base.en.bin`) |
| `language` | `string` | `"en"` | Language code or `"auto"` |
| `n_threads` | `i64` | `4` | CPU threads per `whisper_full_with_state` call |
| `max_tokens` | `i64` | `0` | Token cap per speech segment (`0` = unlimited) |
| `output_format` | `string` | `"json"` | `"json"` (structured object with `start_ms`, `end_ms`, `infer_ms`, `text`, `segments`) or `"text"` |
| `use_gpu` | `bool` | `false` | Enable whisper.cpp GPU backend (e.g. Metal on macOS) if compiled in |
| `fail_on_corrupt_audio` | `bool` | `true` | Reject NaN/Inf audio buffers (pairs with `on_error: skip`) |

---

## Prebuilt Releases & Quick Install

Prebuilt SHA-256 verified bundles are published on [GitHub Releases](https://github.com/lmflow-ai/lmflow-whisper/releases) for **4 desktop & edge platforms**:

| Target | Artifact | Format |
| --- | --- | --- |
| `linux-x86_64` | `lmflow-whisper-<tag>-linux-x86_64.tar.gz` | Shared plugin (`liblmflow_whisper.so`) |
| `linux-aarch64` | `lmflow-whisper-<tag>-linux-aarch64.tar.gz` | Shared plugin (`liblmflow_whisper.so`) |
| `macos-arm64` | `lmflow-whisper-<tag>-macos-arm64.tar.gz` | Shared plugin (`liblmflow_whisper.dylib`) |
| `windows-x86_64` | `lmflow-whisper-<tag>-windows-x86_64.zip` | Shared plugin (`lmflow_whisper.dll`) |

```bash
lmflow plugin install lmflow-whisper
lmflow kernels --json --contracts | grep WhisperTranscribe
```

## Build from Source (Prebuilt LMFlow SDK)

```bash
# 1. Download a prebuilt LMFlow v0.9.0+ SDK tarball (or install via install.sh)
curl -fsSL https://github.com/lmflow-ai/lmflow/releases/download/v0.9.0/lmflow-v0.9.0-linux-x86_64.tar.gz \
  | tar -xz -C /tmp
SDK_DIR=/tmp/lmflow-v0.9.0-linux-x86_64

# 2. Configure & build (automatically fetches whisper.cpp v1.9.6 or pass -DWHISPER_SOURCE_DIR=...)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$SDK_DIR"
cmake --build build --parallel

# 3. Verify contracts, KernelRunner unit tests, Graph::Reset weight reuse, and CLI smoke test
ctest --test-dir build --output-on-failure
```

### Inspect Exported Contracts
```bash
LMFLOW_KERNEL_PATH=./build "$SDK_DIR/bin/lmflow" kernels --json --contracts
```

### Run Streaming Pipeline with `--trace` and `--diag-dot`
```bash
LMFLOW_KERNEL_PATH=./build "$SDK_DIR/bin/lmflow" run pipelines/streaming_transcribe.yaml \
  --json \
  --trace /tmp/whisper-trace.json \
  --diag-dot /tmp/whisper-diag.dot \
  -- \
  wav_path=/path/to/jfk.wav \
  vad_model_path=/path/to/silero-v6.2.0-ggml.bin \
  whisper_model_path=/path/to/ggml-tiny.en.bin \
  output_path=/tmp/transcripts.jsonl \
  chunk_ms=250 repeat=1 silence_between_ms=0 inject_corrupt_chunk=-1 \
  vad_backend=silero vad_threshold=0.50 vad_route_threshold=0.50 \
  whisper_language=en whisper_threads=4 whisper_max_tokens=0 \
  infer_concurrency=1 infer_pool_threads=1 queue_capacity=32 fail_on_corrupt=true
```

For live microphone or compressed audio files (`.mp3`, `.m4a`, `.ogg`, `.flac`) using LMFlow's FFmpeg build (`lmflow-v0.9.0-*-ffmpeg.tar.gz`), see [`pipelines/ffmpeg_audio_transcribe.yaml`](pipelines/ffmpeg_audio_transcribe.yaml).

---

## Reproducible Latency & Peak RSS Benchmark

Measured with [`benchmarks/run_benchmark.py`](benchmarks/run_benchmark.py) driving `lmflow run --json --trace --diag-dot` on Linux `x86_64` (Ubuntu 24.04, 64 vCPU host) using LMFlow `v0.7.0` SDK, `whisper.cpp v1.9.6`, Silero VAD `v6.2.0` GGML (`for-tests-silero-v6.2.0-ggml.bin`), `for-tests-ggml-tiny.en.bin`, and `jfk.wav` repeated 3× (`26.29 s` speech across 12 VAD-gated segments, `max_tokens=32`):

| Profile | `max_in_flight` × `n_threads` | Wall Time | Wall RTF | Peak RSS | Silero VAD p50 / p95 | Whisper `process` p50 / p95 | `vad_router` p50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `serial_1x` | `1 × 4` | **5018.8 ms** | **0.191×** (5.2× real-time) | **148.5 MB** | 2.20 / 2.65 ms | 404.4 / 436.9 ms | 0.004 ms |
| `parallel_4x` | `4 × 2` | **2516.6 ms** | **0.096×** (10.4× real-time) | **515.8 MB** | 1.11 / 2.36 ms | 761.9 / 794.3 ms | 0.005 ms |

> Note: `parallel_4x` shares a single resident `whisper_context` across 4 concurrent `whisper_state*` slots, achieving **2.0× end-to-end throughput speedup** while trading extra per-slot decoder state memory (`~92 MB` per concurrent slot) — an exact illustration of tuning `max_in_flight` vs peak RSS via `lmflow run --json --trace`.

### Physical Android `arm64-v8a` Benchmark (8-Core ARMv9 Mobile CPU)

Measured on a physical Android `arm64-v8a` mobile device (8-core ARMv9 CPU `4x2.6 GHz + 4x2.0 GHz`, `asimdhp`/`asimddp`/`i8mm`) statically linking prebuilt `lmflow-v0.7.0-android-arm64` + `whisper.cpp v1.9.6` (compiled with NDK r27c `-march=armv8.2-a+fp16+dotprod+i8mm`):

- `whisper_plugin_test`: **ALL PASSED** on-device.
- Real speech transcription (`jfk.wav x 3 = 33.8 s`, Silero VAD `v6.2.0` GGML gating 12 voiced segments, exact JFK transcript):

| Whisper Model | Profile (`max_in_flight x n_threads`) | Wall Time | Wall RTF | Peak RSS (`VmHWM`) |
| --- | --- | ---: | ---: | ---: |
| `ggml-tiny.en-q5_1.bin` (31 MB Q5_1) | `serial_1x_4t` (`1 x 4`) | 11,879.4 ms | **0.351x** (2.85x real-time) | **179.7 MB** |
| `ggml-tiny.en-q5_1.bin` (31 MB Q5_1) | `parallel_2x_2t` (`2 x 2`) | 11,200.0 ms | **0.331x** (3.02x real-time) | 283.2 MB |
| `ggml-tiny.en-q5_1.bin` (31 MB Q5_1) | `parallel_4x_1t` (`4 x 1`) | **10,953.6 ms** | **0.324x** (3.09x real-time) | 487.9 MB |
| `ggml-tiny.en.bin` (75 MB FP16) | `serial_1x_4t` (`1 x 4`) | 13,941.7 ms | **0.412x** (2.43x real-time) | **221.8 MB** |
| `ggml-tiny.en.bin` (75 MB FP16) | `parallel_2x_2t` (`2 x 2`) | 13,113.0 ms | **0.388x** (2.58x real-time) | 324.6 MB |
| `ggml-tiny.en.bin` (75 MB FP16) | `parallel_4x_1t` (`4 x 1`) | **12,818.8 ms** | **0.379x** (2.64x real-time) | 533.8 MB |

> On big.LITTLE mobile SoCs (`4x2.6 GHz + 4x2.0 GHz`), keeping total active Whisper threads `<= 4` (matching the performance cluster) beats 8-thread oversubscription (`parallel_2x_4t`: 0.371x RTF vs `parallel_4x_1t`: 0.324x RTF), while `serial_1x_4t` delivers **2.85x real-time** within **180 MB** peak RSS.

### Reproduce Locally
```bash
python3 benchmarks/run_benchmark.py \
  --cli "$SDK_DIR/bin/lmflow" \
  --plugin-dir ./build \
  --yaml pipelines/streaming_transcribe.yaml \
  --wav build/_deps/whisper_cpp-src/samples/jfk.wav \
  --whisper-model build/_deps/whisper_cpp-src/models/for-tests-ggml-tiny.en.bin \
  --vad-model build/_deps/whisper_cpp-src/models/for-tests-silero-v6.2.0-ggml.bin \
  --out-dir /tmp/whisper-bench \
  --repeat 3 --max-tokens 32
```

---

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
