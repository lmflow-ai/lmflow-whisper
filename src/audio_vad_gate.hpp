// audio_vad_gate.hpp — streaming Silero VAD (GGML via whisper.cpp) + Energy VAD kernel.
#ifndef LMFLOW_WHISPER_AUDIO_VAD_GATE_HPP_
#define LMFLOW_WHISPER_AUDIO_VAD_GATE_HPP_

#include <whisper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

#include <lmflow/flow.hpp>

#include "audio_utils.hpp"

namespace lmflow_whisper {

class AudioVadGate : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
    c.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }

  ~AudioVadGate() noexcept(false) override { ReleaseModel(); }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    const bool verbose = cc.OptionBool("verbose", false);
    ConfigureWhisperLogging(verbose);

    backend_ = cc.OptionStr("vad_backend", "auto");
    vad_model_path_ = cc.OptionStr("vad_model_path", "");
    mode_ = cc.OptionStr("mode", "gate");
    if (mode_ != "gate" && mode_ != "annotate") {
      return cc.Fail("AudioVadGate: 'mode' must be 'gate' or 'annotate'");
    }
    if (backend_ == "auto") {
      backend_ = vad_model_path_.empty() ? "energy" : "silero";
    }
    if (backend_ != "energy" && backend_ != "silero") {
      return cc.Fail("AudioVadGate: 'vad_backend' must be 'auto', 'silero', or 'energy'");
    }

    if (cc.HasOption("threshold")) {
      const double thr = cc.OptionF64("threshold", 0.50);
      if (!(thr > 0.0 && thr < 1.0)) {
        return cc.Fail("AudioVadGate: 'threshold' must be in (0.0, 1.0)");
      }
      threshold_ = static_cast<float>(thr);
    }

    if (cc.HasOption("energy_threshold")) {
      const double energy_thr = cc.OptionF64("energy_threshold", 0.015);
      if (!(energy_thr > 0.0 && energy_thr < 1.0)) {
        return cc.Fail("AudioVadGate: 'energy_threshold' must be in (0.0, 1.0)");
      }
      energy_threshold_ = static_cast<float>(energy_thr);
    }

    if (cc.HasOption("min_speech_ms")) {
      const int64_t opt_i64 = cc.OptionI64("min_speech_ms", 250);
      if (opt_i64 <= 0 || opt_i64 > 30000) {
        return cc.Fail("AudioVadGate: 'min_speech_ms' must be in [1, 30000]");
      }
      min_speech_ms_ = static_cast<int>(opt_i64);
    }
    if (cc.HasOption("min_silence_ms")) {
      const int64_t opt_i64 = cc.OptionI64("min_silence_ms", 300);
      if (opt_i64 <= 0 || opt_i64 > 30000) {
        return cc.Fail("AudioVadGate: 'min_silence_ms' must be in [1, 30000]");
      }
      min_silence_ms_ = static_cast<int>(opt_i64);
    }
    if (cc.HasOption("max_speech_ms")) {
      const int64_t opt_i64 = cc.OptionI64("max_speech_ms", 15000);
      if (opt_i64 < min_speech_ms_ || opt_i64 > 60000) {
        return cc.Fail("AudioVadGate: 'max_speech_ms' must be in [min_speech_ms, 60000]");
      }
      max_speech_ms_ = static_cast<int>(opt_i64);
    }
    if (cc.HasOption("speech_pad_ms")) {
      const int64_t opt_i64 = cc.OptionI64("speech_pad_ms", 150);
      if (opt_i64 < 0 || opt_i64 > 2000) {
        return cc.Fail("AudioVadGate: 'speech_pad_ms' must be in [0, 2000]");
      }
      speech_pad_ms_ = static_cast<int>(opt_i64);
    }
    if (cc.HasOption("n_threads")) {
      const int64_t opt_i64 = cc.OptionI64("n_threads", 2);
      if (opt_i64 <= 0 || opt_i64 > 64) {
        return cc.Fail("AudioVadGate: 'n_threads' must be in [1, 64]");
      }
      n_threads_ = static_cast<int>(opt_i64);
    }
    if (cc.HasOption("sample_rate")) {
      const int64_t opt_i64 = cc.OptionI64("sample_rate", 16000);
      if (opt_i64 <= 0 || opt_i64 > 384000) {
        return cc.Fail("AudioVadGate: 'sample_rate' must be in [1, 384000]");
      }
      default_sample_rate_ = static_cast<int>(opt_i64);
    }
    fail_on_corrupt_chunk_ = cc.OptionBool("fail_on_corrupt_chunk", true);

    if (backend_ == "silero") {
      if (vad_model_path_.empty()) {
        return cc.Fail("AudioVadGate: 'vad_model_path' is required when vad_backend='silero'");
      }
      whisper_vad_context_params vparams = whisper_vad_default_context_params();
      vparams.n_threads = n_threads_;
      vparams.use_gpu = false;
      vctx_ = whisper_vad_init_from_file_with_params(vad_model_path_.c_str(), vparams);
      if (!vctx_) {
        return cc.Fail(("AudioVadGate: failed to load Silero VAD GGML model: " + vad_model_path_).c_str());
      }
      cc.CounterAdd("vad.model_loads", 1);
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context& /*cc*/) override {
    ResetRunState();
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    const lmflow::Packet pkt = cc.Input(0);
    PcmChunk chunk;
    std::string err;
    if (!ExtractMono16kAudio(pkt, default_sample_rate_, &chunk, &err)) {
      return cc.Fail(("AudioVadGate: " + err).c_str());
    }
    cc.CounterAdd("vad.chunks_in", 1);

    if (chunk.has_non_finite) {
      cc.CounterAdd("vad.corrupt_chunks", 1);
      if (fail_on_corrupt_chunk_) {
        return cc.Fail("AudioVadGate: corrupt PCM chunk contains NaN/Inf samples");
      }
      for (float& s : chunk.mono_16k) {
        if (!std::isfinite(s)) s = 0.0f;
      }
    }

    last_input_ts_ = std::max(last_input_ts_, chunk.timestamp_us);
    if (chunk.mono_16k.empty()) {
      cc.CounterAdd("vad.chunks_dropped", 1);
      return lmflow::Status::Ok();
    }

    std::vector<float> window_probs;
    if (!ScoreWindows(chunk.mono_16k, &window_probs, &err)) {
      return cc.Fail(("AudioVadGate: " + err).c_str());
    }
    float max_prob = 0.0f;
    for (float p : window_probs) {
      max_prob = std::max(max_prob, p);
    }

    if (mode_ == "annotate") {
      const int64_t emit_ts = NextMonotonicTs(chunk.timestamp_us);
      lmflow::Packet out = MakeMono16kPacket(chunk.mono_16k, emit_ts);
      if (out.IsEmpty()) {
        return cc.Fail("AudioVadGate: failed to allocate output BUFFER");
      }
      const bool is_speech = max_prob >= threshold_;
      out.SetMetadata("vad_confidence", static_cast<double>(max_prob));
      out.SetMetadata("vad_speech", is_speech);
      out.SetMetadata("vad.backend", backend_.c_str());
      const int64_t start_ms = (processed_samples_ * 1000LL) / kWhisperSampleRate;
      const int64_t dur_ms =
          (static_cast<int64_t>(chunk.mono_16k.size()) * 1000LL) / kWhisperSampleRate;
      out.SetMetadata("vad.start_ms", start_ms);
      out.SetMetadata("vad.end_ms", start_ms + dur_ms);
      out.SetMetadata("vad.duration_ms", dur_ms);
      processed_samples_ += static_cast<int64_t>(chunk.mono_16k.size());
      if (is_speech) {
        cc.CounterAdd("vad.speech_chunks", 1);
      } else {
        cc.CounterAdd("vad.silence_chunks", 1);
      }
      cc.Emit(0, std::move(out));
      return lmflow::Status::Ok();
    }

    // Gate mode: stateful streaming utterance segmentation across 32 ms frames.
    const size_t pad_samples =
        (static_cast<size_t>(speech_pad_ms_) * kWhisperSampleRate) / 1000;
    const size_t min_speech_samples =
        (static_cast<size_t>(min_speech_ms_) * kWhisperSampleRate) / 1000;
    const size_t min_silence_samples =
        (static_cast<size_t>(min_silence_ms_) * kWhisperSampleRate) / 1000;
    const size_t max_speech_samples =
        (static_cast<size_t>(max_speech_ms_) * kWhisperSampleRate) / 1000;

    constexpr size_t kWindowSamples = 512;  // 32 ms @ 16 kHz
    const size_t n_total = chunk.mono_16k.size();
    bool emitted_any = false;

    for (size_t wi = 0; wi < window_probs.size(); ++wi) {
      const size_t s0 = wi * kWindowSamples;
      const size_t s1 = std::min(s0 + kWindowSamples, n_total);
      if (s0 >= s1) break;
      const size_t win_len = s1 - s0;
      const float prob = window_probs[wi];
      const bool frame_speech = prob >= threshold_;

      if (!in_speech_) {
        if (frame_speech) {
          in_speech_ = true;
          trailing_silence_samples_ = 0;
          segment_peak_prob_ = prob;
          segment_start_sample_ =
              std::max<int64_t>(0, processed_samples_ - static_cast<int64_t>(pre_roll_.size()));
          segment_pcm_.assign(pre_roll_.begin(), pre_roll_.end());
          pre_roll_.clear();
          segment_pcm_.insert(segment_pcm_.end(),
                              chunk.mono_16k.begin() + static_cast<ptrdiff_t>(s0),
                              chunk.mono_16k.begin() + static_cast<ptrdiff_t>(s1));
        } else if (pad_samples > 0) {
          for (size_t i = s0; i < s1; ++i) {
            pre_roll_.push_back(chunk.mono_16k[i]);
          }
          while (pre_roll_.size() > pad_samples) {
            pre_roll_.pop_front();
          }
        }
      } else {
        segment_pcm_.insert(segment_pcm_.end(),
                            chunk.mono_16k.begin() + static_cast<ptrdiff_t>(s0),
                            chunk.mono_16k.begin() + static_cast<ptrdiff_t>(s1));
        segment_peak_prob_ = std::max(segment_peak_prob_, prob);

        if (frame_speech) {
          trailing_silence_samples_ = 0;
        } else {
          trailing_silence_samples_ += win_len;
        }

        const bool silence_ended = trailing_silence_samples_ >= min_silence_samples;
        const bool reached_max = segment_pcm_.size() >= max_speech_samples;
        if (silence_ended || reached_max) {
          if (silence_ended && trailing_silence_samples_ > pad_samples) {
            const size_t trim = trailing_silence_samples_ - pad_samples;
            if (trim < segment_pcm_.size()) {
              segment_pcm_.resize(segment_pcm_.size() - trim);
            }
          }
          if (segment_pcm_.size() >= min_speech_samples) {
            if (!EmitSegment(cc, chunk.timestamp_us)) {
              return cc.Fail("AudioVadGate: failed to allocate speech segment BUFFER");
            }
            emitted_any = true;
          } else {
            cc.CounterAdd("vad.short_segments_dropped", 1);
          }
          in_speech_ = false;
          segment_pcm_.clear();
          trailing_silence_samples_ = 0;
          segment_peak_prob_ = 0.0f;
          if (vctx_) {
            whisper_vad_reset_state(vctx_);
          }
        }
      }

      processed_samples_ += static_cast<int64_t>(win_len);
    }

    if (!emitted_any && !in_speech_) {
      cc.CounterAdd("vad.chunks_dropped", 1);
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status EndRun(lmflow::Context& cc) override {
    if (mode_ == "gate" && in_speech_ &&
        cc.TerminationKind() == LMFLOW_TERMINATION_NORMAL) {
      const size_t min_speech_samples =
          (static_cast<size_t>(min_speech_ms_) * kWhisperSampleRate) / 1000;
      if (segment_pcm_.size() >= min_speech_samples) {
        const int64_t flush_ts = std::max(last_input_ts_ + 1, last_emitted_ts_ + 1);
        if (!EmitSegment(cc, flush_ts)) {
          return cc.Fail("AudioVadGate: failed to allocate flushed speech segment BUFFER");
        }
      } else {
        cc.CounterAdd("vad.short_segments_dropped", 1);
      }
    }
    in_speech_ = false;
    segment_pcm_.clear();
    pre_roll_.clear();
    return lmflow::Status::Ok();
  }

  lmflow::Status Shutdown(lmflow::Context& /*cc*/) override {
    ReleaseModel();
    return lmflow::Status::Ok();
  }

 private:
  void ReleaseModel() {
    if (vctx_) {
      whisper_vad_free(vctx_);
      vctx_ = nullptr;
    }
  }

  void ResetRunState() {
    in_speech_ = false;
    segment_pcm_.clear();
    pre_roll_.clear();
    trailing_silence_samples_ = 0;
    segment_peak_prob_ = 0.0f;
    segment_start_sample_ = 0;
    processed_samples_ = 0;
    segment_index_ = 0;
    last_input_ts_ = -1;
    last_emitted_ts_ = -1;
    if (vctx_) {
      whisper_vad_reset_state(vctx_);
    }
  }

  int64_t NextMonotonicTs(int64_t desired_ts) {
    const int64_t ts = std::max(desired_ts, last_emitted_ts_ + 1);
    last_emitted_ts_ = ts;
    return ts;
  }

  bool EmitSegment(lmflow::Context& cc, int64_t desired_ts) {
    const int64_t emit_ts = NextMonotonicTs(desired_ts);
    lmflow::Packet out = MakeMono16kPacket(segment_pcm_, emit_ts);
    if (out.IsEmpty()) return false;

    const int64_t start_ms = (segment_start_sample_ * 1000LL) / kWhisperSampleRate;
    const int64_t dur_ms =
        (static_cast<int64_t>(segment_pcm_.size()) * 1000LL) / kWhisperSampleRate;
    out.SetMetadata("vad_confidence", static_cast<double>(segment_peak_prob_));
    out.SetMetadata("vad_speech", true);
    out.SetMetadata("vad.backend", backend_.c_str());
    out.SetMetadata("vad.segment_index", segment_index_);
    out.SetMetadata("vad.start_ms", start_ms);
    out.SetMetadata("vad.end_ms", start_ms + dur_ms);
    out.SetMetadata("vad.duration_ms", dur_ms);
    ++segment_index_;
    cc.CounterAdd("vad.speech_segments_out", 1);
    cc.Emit(0, std::move(out));
    return true;
  }

  bool ScoreWindows(const std::vector<float>& pcm_16k, std::vector<float>* probs,
                    std::string* error) {
    probs->clear();
    if (pcm_16k.empty()) return true;

    if (backend_ == "silero") {
      if (!whisper_vad_detect_speech_no_reset(
              vctx_, pcm_16k.data(), static_cast<int>(pcm_16k.size()))) {
        *error = "whisper_vad_detect_speech_no_reset failed";
        return false;
      }
      const int n = whisper_vad_n_probs(vctx_);
      const float* raw = whisper_vad_probs(vctx_);
      if (n <= 0 || !raw) {
        *error = "whisper_vad returned no probabilities";
        return false;
      }
      probs->assign(raw, raw + n);
      return true;
    }

    // Energy VAD over 512-sample (32 ms) windows.
    constexpr size_t kWindow = 512;
    const size_t n_windows = (pcm_16k.size() + kWindow - 1) / kWindow;
    probs->reserve(n_windows);
    for (size_t w = 0; w < n_windows; ++w) {
      const size_t s0 = w * kWindow;
      const size_t s1 = std::min(s0 + kWindow, pcm_16k.size());
      double sum_sq = 0.0;
      for (size_t i = s0; i < s1; ++i) {
        const double v = static_cast<double>(pcm_16k[i]);
        sum_sq += v * v;
      }
      const double rms = std::sqrt(sum_sq / static_cast<double>(s1 - s0));
      const double ratio = rms / static_cast<double>(energy_threshold_);
      const double score = 1.0 / (1.0 + std::exp(-4.0 * (ratio - 1.0)));
      probs->push_back(static_cast<float>(score));
    }
    return true;
  }

  std::string backend_ = "auto";
  std::string vad_model_path_;
  std::string mode_ = "gate";
  float threshold_ = 0.50f;
  float energy_threshold_ = 0.015f;
  int min_speech_ms_ = 250;
  int min_silence_ms_ = 300;
  int max_speech_ms_ = 15000;
  int speech_pad_ms_ = 150;
  int n_threads_ = 1;
  int default_sample_rate_ = kWhisperSampleRate;
  bool fail_on_corrupt_chunk_ = false;

  whisper_vad_context* vctx_ = nullptr;

  bool in_speech_ = false;
  std::vector<float> segment_pcm_;
  std::deque<float> pre_roll_;
  size_t trailing_silence_samples_ = 0;
  float segment_peak_prob_ = 0.0f;
  int64_t segment_start_sample_ = 0;
  int64_t processed_samples_ = 0;
  int64_t segment_index_ = 0;
  int64_t last_input_ts_ = -1;
  int64_t last_emitted_ts_ = -1;
};

}  // namespace lmflow_whisper

#endif  // LMFLOW_WHISPER_AUDIO_VAD_GATE_HPP_
