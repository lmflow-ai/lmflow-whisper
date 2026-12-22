// wav_audio_source.hpp — zero-dependency RIFF/WAV (PCM16 / IEEE F32) streaming source.
#ifndef LMFLOW_WHISPER_WAV_AUDIO_SOURCE_HPP_
#define LMFLOW_WHISPER_WAV_AUDIO_SOURCE_HPP_

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include <lmflow/flow.hpp>

#include "audio_utils.hpp"

namespace lmflow_whisper {

class WavAudioSource : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    const char* path_cstr = nullptr;
    if (cc.RequireOption("path", &path_cstr) != LMFLOW_OK || !path_cstr || !*path_cstr) {
      return cc.Fail("WavAudioSource: required option 'path' is missing or empty");
    }
    path_ = path_cstr;
    if (cc.HasOption("chunk_ms")) {
      const int64_t chunk_ms = cc.OptionI64("chunk_ms", 250);
      if (chunk_ms <= 0 || chunk_ms > 30000) {
        return cc.Fail("WavAudioSource: 'chunk_ms' must be in [1, 30000]");
      }
      chunk_ms_ = static_cast<int>(chunk_ms);
    }
    if (cc.HasOption("repeat")) {
      const int64_t repeat = cc.OptionI64("repeat", 1);
      if (repeat <= 0 || repeat > 1000) {
        return cc.Fail("WavAudioSource: 'repeat' must be in [1, 1000]");
      }
      repeat_ = static_cast<int>(repeat);
    }
    if (cc.HasOption("silence_between_ms")) {
      const int64_t pad_ms = cc.OptionI64("silence_between_ms", 0);
      if (pad_ms < 0 || pad_ms > 10000) {
        return cc.Fail("WavAudioSource: 'silence_between_ms' must be in [0, 10000]");
      }
      silence_between_ms_ = static_cast<int>(pad_ms);
    }
    if (cc.HasOption("inject_corrupt_chunk_index")) {
      const int64_t corrupt_idx = cc.OptionI64("inject_corrupt_chunk_index", -1);
      if (corrupt_idx < -1) {
        return cc.Fail("WavAudioSource: 'inject_corrupt_chunk_index' must be >= -1");
      }
      inject_corrupt_chunk_index_ = corrupt_idx;
    }

    std::string err;
    if (!LoadWavFile(path_, &err)) {
      return cc.Fail(err.c_str());
    }
    cc.CounterAdd("wav.files_loaded", 1);
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context& /*cc*/) override {
    cursor_frame_ = 0;
    chunk_index_ = 0;
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    if (cursor_frame_ >= total_frames_) {
      cc.SourceDone();
      return lmflow::Status::Ok();
    }

    const int64_t frames_per_chunk = std::max<int64_t>(
        1, (static_cast<int64_t>(sample_rate_) * chunk_ms_) / 1000);
    const int64_t count = std::min(frames_per_chunk, total_frames_ - cursor_frame_);
    const int64_t ts_us = (cursor_frame_ * 1000000LL) / sample_rate_;

    const int64_t shape[2] = {count, channels_};
    LMFlowBuffer buf{};
    lmflow::Packet pkt = lmflow::Packet::NewBuffer(2, shape, LMFLOW_DTYPE_F32, &buf);
    if (pkt.IsEmpty() || !buf.data) {
      return cc.Fail("WavAudioSource: failed to allocate output BUFFER");
    }

    const size_t offset = static_cast<size_t>(cursor_frame_) * static_cast<size_t>(channels_);
    const size_t n_floats = static_cast<size_t>(count) * static_cast<size_t>(channels_);
    std::memcpy(buf.data, pcm_.data() + offset, n_floats * sizeof(float));

    if (inject_corrupt_chunk_index_ >= 0 && chunk_index_ == inject_corrupt_chunk_index_ &&
        n_floats > 0) {
      static_cast<float*>(buf.data)[0] = std::numeric_limits<float>::quiet_NaN();
      cc.CounterAdd("wav.corrupt_injected", 1);
    }

    SetAudioMetadata(pkt, sample_rate_, channels_);
    pkt.At(ts_us);

    cursor_frame_ += count;
    ++chunk_index_;
    cc.CounterAdd("wav.chunks_emitted", 1);
    cc.Emit(0, std::move(pkt));
    return lmflow::Status::Ok();
  }

 private:
  static uint16_t ReadU16LE(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
  }
  static uint32_t ReadU32LE(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
  }

  bool LoadWavFile(const std::string& file_path, std::string* error) {
    std::ifstream in(file_path, std::ios::binary | std::ios::ate);
    if (!in) {
      *error = "WavAudioSource: cannot open WAV file: " + file_path;
      return false;
    }
    const std::streamsize size = in.tellg();
    if (size < 44) {
      *error = "WavAudioSource: WAV file too small (< 44 bytes): " + file_path;
      return false;
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    in.seekg(0, std::ios::beg);
    if (!in.read(reinterpret_cast<char*>(bytes.data()), size)) {
      *error = "WavAudioSource: failed reading WAV file: " + file_path;
      return false;
    }
    if (std::memcmp(bytes.data(), "RIFF", 4) != 0 ||
        std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) {
      *error = "WavAudioSource: invalid RIFF/WAVE header: " + file_path;
      return false;
    }

    bool have_fmt = false;
    bool have_data = false;
    uint16_t audio_format = 0;
    uint16_t channels = 0;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;
    const uint8_t* data_ptr = nullptr;
    size_t data_bytes = 0;

    size_t pos = 12;
    while (pos + 8 <= bytes.size()) {
      const uint8_t* hdr = bytes.data() + pos;
      const uint32_t chunk_sz = ReadU32LE(hdr + 4);
      pos += 8;
      if (pos + chunk_sz > bytes.size()) {
        break;
      }
      if (std::memcmp(hdr, "fmt ", 4) == 0 && chunk_sz >= 16) {
        audio_format = ReadU16LE(bytes.data() + pos + 0);
        channels = ReadU16LE(bytes.data() + pos + 2);
        sample_rate = ReadU32LE(bytes.data() + pos + 4);
        bits_per_sample = ReadU16LE(bytes.data() + pos + 14);
        have_fmt = true;
      } else if (std::memcmp(hdr, "data", 4) == 0) {
        data_ptr = bytes.data() + pos;
        data_bytes = chunk_sz;
        have_data = true;
      }
      pos += chunk_sz + (chunk_sz & 1u);
    }

    if (!have_fmt || !have_data || channels == 0 || sample_rate == 0) {
      *error = "WavAudioSource: missing fmt/data chunk in WAV: " + file_path;
      return false;
    }

    std::vector<float> single_pass;
    if (audio_format == 1 && bits_per_sample == 16) {
      const size_t n_samples = data_bytes / 2;
      single_pass.resize(n_samples);
      for (size_t i = 0; i < n_samples; ++i) {
        const int16_t s = static_cast<int16_t>(ReadU16LE(data_ptr + i * 2));
        single_pass[i] = static_cast<float>(s) / 32768.0f;
      }
    } else if (audio_format == 3 && bits_per_sample == 32) {
      const size_t n_samples = data_bytes / 4;
      single_pass.resize(n_samples);
      std::memcpy(single_pass.data(), data_ptr, n_samples * sizeof(float));
    } else {
      *error = "WavAudioSource: only PCM16 (fmt=1, 16-bit) and IEEE F32 (fmt=3, 32-bit) WAV are supported";
      return false;
    }

    const size_t single_frames = single_pass.size() / channels;
    single_pass.resize(single_frames * channels);

    const size_t pad_frames = (static_cast<size_t>(sample_rate) *
                               static_cast<size_t>(silence_between_ms_)) /
                              1000;
    pcm_.clear();
    pcm_.reserve(static_cast<size_t>(repeat_) * (single_frames + pad_frames) * channels);
    for (int r = 0; r < repeat_; ++r) {
      pcm_.insert(pcm_.end(), single_pass.begin(), single_pass.end());
      if (pad_frames > 0 && r + 1 < repeat_) {
        pcm_.insert(pcm_.end(), pad_frames * channels, 0.0f);
      }
    }

    sample_rate_ = static_cast<int>(sample_rate);
    channels_ = static_cast<int>(channels);
    total_frames_ = static_cast<int64_t>(pcm_.size() / channels);
    return true;
  }

  std::string path_;
  int chunk_ms_ = 250;
  int repeat_ = 1;
  int silence_between_ms_ = 0;
  int64_t inject_corrupt_chunk_index_ = -1;

  std::vector<float> pcm_;
  int sample_rate_ = kWhisperSampleRate;
  int channels_ = 1;
  int64_t total_frames_ = 0;
  int64_t cursor_frame_ = 0;
  int64_t chunk_index_ = 0;
};

}  // namespace lmflow_whisper

#endif  // LMFLOW_WHISPER_WAV_AUDIO_SOURCE_HPP_
