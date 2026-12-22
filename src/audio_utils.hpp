// audio_utils.hpp — shared PCM buffer, metadata, resampling, option, and logging helpers.
#ifndef LMFLOW_WHISPER_AUDIO_UTILS_HPP_
#define LMFLOW_WHISPER_AUDIO_UTILS_HPP_

#include <ggml.h>
#include <whisper.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

#include <lmflow/flow.hpp>

namespace lmflow_whisper {

constexpr int kWhisperSampleRate = WHISPER_SAMPLE_RATE;  // 16000 Hz

// Thread-safe quiet/verbose logging control for whisper.cpp and ggml.
// Quiet by default so 'lmflow run --json' produces clean JSON on stdout/stderr.
inline std::atomic<bool>& VerboseLoggingFlag() {
  static std::atomic<bool> verbose{false};
  return verbose;
}

inline void WhisperLogCallback(enum ggml_log_level level, const char* text,
                               void* /*user_data*/) {
  if (!text) return;
  if (VerboseLoggingFlag().load(std::memory_order_relaxed) ||
      level == GGML_LOG_LEVEL_ERROR) {
    std::fputs(text, stderr);
  }
}

inline void ConfigureWhisperLogging(bool verbose) {
  static std::once_flag once;
  if (verbose) {
    VerboseLoggingFlag().store(true, std::memory_order_relaxed);
  }
  std::call_once(once, []() {
    ggml_log_set(WhisperLogCallback, nullptr);
    whisper_log_set(WhisperLogCallback, nullptr);
  });
}

inline std::string JsonEscape(const std::string& input) {
  std::string out;
  out.reserve(input.size() + 8);
  for (unsigned char ch : input) {
    switch (ch) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (ch < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(ch));
          out += buf;
        } else {
          out.push_back(static_cast<char>(ch));
        }
        break;
    }
  }
  return out;
}

inline std::string TrimWhitespace(const std::string& s) {
  size_t begin = 0;
  while (begin < s.size() &&
         (s[begin] == ' ' || s[begin] == '\t' || s[begin] == '\r' || s[begin] == '\n')) {
    ++begin;
  }
  size_t end = s.size();
  while (end > begin &&
         (s[end - 1] == ' ' || s[end - 1] == '\t' || s[end - 1] == '\r' || s[end - 1] == '\n')) {
    --end;
  }
  return s.substr(begin, end - begin);
}

inline void SetAudioMetadata(lmflow::Packet& pkt, int sample_rate, int channels) {
  pkt.SetMetadata("audio.sample_rate", static_cast<int64_t>(sample_rate));
  pkt.SetMetadata("audio.channels", static_cast<int64_t>(channels));
  pkt.SetMetadata("audio.sample_format", "f32");
}

struct PcmChunk {
  std::vector<float> mono_16k;
  int source_sample_rate = kWhisperSampleRate;
  int source_channels = 1;
  int64_t source_frames = 0;
  int64_t timestamp_us = 0;
  bool has_non_finite = false;
};

// Linearly resample mono F32 PCM from src_rate to dst_rate.
inline std::vector<float> ResampleMonoLinear(const std::vector<float>& in,
                                             int src_rate, int dst_rate) {
  if (in.empty() || src_rate <= 0 || dst_rate <= 0 || src_rate == dst_rate) {
    return in;
  }
  const double ratio = static_cast<double>(dst_rate) / static_cast<double>(src_rate);
  const size_t out_len = std::max<size_t>(
      1, static_cast<size_t>(std::llround(static_cast<double>(in.size()) * ratio)));
  std::vector<float> out(out_len, 0.0f);
  const double step = static_cast<double>(src_rate) / static_cast<double>(dst_rate);
  for (size_t i = 0; i < out_len; ++i) {
    const double pos = static_cast<double>(i) * step;
    const size_t idx0 = static_cast<size_t>(pos);
    const size_t idx1 = std::min(idx0 + 1, in.size() - 1);
    const float frac = static_cast<float>(pos - static_cast<double>(idx0));
    out[i] = in[idx0] * (1.0f - frac) + in[idx1] * frac;
  }
  return out;
}

// Extracts an LMFlow audio Buffer packet ([frames, channels] or 1D [frames], F32 CPU)
// into 16 kHz mono F32 PCM suitable for Silero VAD and whisper.cpp.
inline bool ExtractMono16kAudio(const lmflow::Packet& pkt, int default_sample_rate,
                                PcmChunk* out, std::string* error) {
  LMFlowBuffer buf{};
  if (!pkt.AsBuffer(&buf)) {
    if (error) *error = "expected BUFFER packet containing F32 PCM audio";
    return false;
  }
  if (buf.device != LMFLOW_DEVICE_CPU) {
    if (error) *error = "audio BUFFER must reside on CPU";
    return false;
  }
  if (buf.dtype != LMFLOW_DTYPE_F32) {
    if (error) *error = "audio BUFFER dtype must be LMFLOW_DTYPE_F32";
    return false;
  }
  if (buf.ndim != 1 && buf.ndim != 2) {
    if (error) *error = "audio BUFFER must be 1D [frames] or 2D [frames, channels]";
    return false;
  }

  const int64_t frames = buf.shape[0];
  const int64_t channels = (buf.ndim == 2) ? buf.shape[1] : 1;
  if (frames < 0 || channels <= 0) {
    if (error) *error = "audio BUFFER has invalid shape";
    return false;
  }
  if (frames > 0 && !buf.data) {
    if (error) *error = "audio BUFFER data pointer is null";
    return false;
  }
  if (buf.strides[0] < 0 || (buf.ndim == 2 && buf.strides[1] < 0)) {
    if (error) *error = "audio BUFFER has negative stride";
    return false;
  }

  int sample_rate = default_sample_rate > 0 ? default_sample_rate : kWhisperSampleRate;
  int64_t meta_sr = 0;
  if (pkt.Metadata("audio.sample_rate", &meta_sr)) {
    if (meta_sr <= 0 || meta_sr > 384000) {
      if (error) *error = "audio.sample_rate metadata is out of valid range (1..384000)";
      return false;
    }
    sample_rate = static_cast<int>(meta_sr);
  }
  int64_t meta_ch = 0;
  if (pkt.Metadata("audio.channels", &meta_ch) && meta_ch != channels) {
    if (error) *error = "audio.channels metadata does not match buffer channel dimension";
    return false;
  }

  std::vector<float> mono(static_cast<size_t>(frames), 0.0f);
  const auto* base = static_cast<const uint8_t*>(buf.data);
  bool non_finite = false;
  const float inv_ch = 1.0f / static_cast<float>(channels);

  for (int64_t i = 0; i < frames; ++i) {
    const auto* row = base + static_cast<size_t>(i) * static_cast<size_t>(buf.strides[0]);
    float sum = 0.0f;
    for (int64_t c = 0; c < channels; ++c) {
      float sample = 0.0f;
      const size_t col_off = (buf.ndim == 2)
                                 ? static_cast<size_t>(c) * static_cast<size_t>(buf.strides[1])
                                 : 0;
      std::memcpy(&sample, row + col_off, sizeof(float));
      if (!std::isfinite(sample)) {
        non_finite = true;
      }
      sum += sample;
    }
    mono[static_cast<size_t>(i)] = sum * inv_ch;
  }

  out->source_sample_rate = sample_rate;
  out->source_channels = static_cast<int>(channels);
  out->source_frames = frames;
  out->timestamp_us = pkt.Timestamp() >= 0 ? pkt.Timestamp() : 0;
  out->has_non_finite = non_finite;

  if (sample_rate != kWhisperSampleRate && !non_finite && !mono.empty()) {
    out->mono_16k = ResampleMonoLinear(mono, sample_rate, kWhisperSampleRate);
  } else {
    out->mono_16k = std::move(mono);
  }
  return true;
}

inline lmflow::Packet MakeMono16kPacket(const std::vector<float>& samples,
                                        int64_t timestamp_us) {
  const int64_t shape[2] = {static_cast<int64_t>(samples.size()), 1};
  LMFlowBuffer buf{};
  lmflow::Packet pkt = lmflow::Packet::NewBuffer(2, shape, LMFLOW_DTYPE_F32, &buf);
  if (pkt.IsEmpty()) return {};
  if (!samples.empty() && buf.data) {
    std::memcpy(buf.data, samples.data(), samples.size() * sizeof(float));
  }
  SetAudioMetadata(pkt, kWhisperSampleRate, 1);
  pkt.At(timestamp_us);
  return pkt;
}

}  // namespace lmflow_whisper

#endif  // LMFLOW_WHISPER_AUDIO_UTILS_HPP_
