// whisper_transcribe.hpp — thread-safe whisper.cpp transcription kernel with Reset() reuse.
#ifndef LMFLOW_WHISPER_TRANSCRIBE_HPP_
#define LMFLOW_WHISPER_TRANSCRIBE_HPP_

#include <whisper.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

#include <lmflow/flow.hpp>

#include "audio_utils.hpp"

namespace lmflow_whisper {

class WhisperTranscribe : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
    c.OutputSetBuiltin(0, LMFLOW_TYPE_STR);
  }

  ~WhisperTranscribe() noexcept(false) override { ReleaseModel(); }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    const bool verbose = cc.OptionBool("verbose", false);
    ConfigureWhisperLogging(verbose);

    const char* model_cstr = nullptr;
    if (cc.RequireOption("model_path", &model_cstr) != LMFLOW_OK || !model_cstr || !*model_cstr) {
      return cc.Fail("WhisperTranscribe: required option 'model_path' is missing or empty");
    }
    model_path_ = model_cstr;
    language_ = cc.OptionStr("language", "en");
    translate_ = cc.OptionBool("translate", false);
    use_gpu_ = cc.OptionBool("use_gpu", false);
    single_segment_ = cc.OptionBool("single_segment", false);
    no_context_ = cc.OptionBool("no_context", true);
    output_format_ = cc.OptionStr("output_format", "json");
    fail_on_corrupt_audio_ = cc.OptionBool("fail_on_corrupt_audio", true);

    if (output_format_ != "json" && output_format_ != "text") {
      return cc.Fail("WhisperTranscribe: 'output_format' must be 'json' or 'text'");
    }

    if (cc.HasOption("n_threads")) {
      const int64_t opt_i64 = cc.OptionI64("n_threads", 4);
      if (opt_i64 <= 0 || opt_i64 > 64) {
        return cc.Fail("WhisperTranscribe: 'n_threads' must be in [1, 64]");
      }
      n_threads_ = static_cast<int>(opt_i64);
    }
    if (cc.HasOption("max_tokens")) {
      const int64_t opt_i64 = cc.OptionI64("max_tokens", 0);
      if (opt_i64 < 0 || opt_i64 > 4096) {
        return cc.Fail("WhisperTranscribe: 'max_tokens' must be in [0, 4096]");
      }
      max_tokens_ = static_cast<int>(opt_i64);
    }
    if (cc.HasOption("sample_rate")) {
      const int64_t opt_i64 = cc.OptionI64("sample_rate", 16000);
      if (opt_i64 <= 0 || opt_i64 > 384000) {
        return cc.Fail("WhisperTranscribe: 'sample_rate' must be in [1, 384000]");
      }
      default_sample_rate_ = static_cast<int>(opt_i64);
    }

    whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = use_gpu_;
    cparams.flash_attn = false;
    ctx_ = whisper_init_from_file_with_params_no_state(model_path_.c_str(), cparams);
    if (!ctx_) {
      return cc.Fail(("WhisperTranscribe: failed to load Whisper model: " + model_path_).c_str());
    }

    whisper_state* initial_state = whisper_init_state(ctx_);
    if (!initial_state) {
      ReleaseModel();
      return cc.Fail("WhisperTranscribe: whisper_init_state failed");
    }
    {
      std::lock_guard<std::mutex> lk(state_mu_);
      state_pool_.push_back(initial_state);
    }

    cc.CounterAdd("whisper.model_loads", 1);
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context& /*cc*/) override {
    // Keep ctx_ and pooled whisper_state* resident across Graph::Reset().
    run_segment_seq_.store(0, std::memory_order_relaxed);
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    const lmflow::Packet pkt = cc.Input(0);
    PcmChunk chunk;
    std::string err;
    if (!ExtractMono16kAudio(pkt, default_sample_rate_, &chunk, &err)) {
      return cc.Fail(("WhisperTranscribe: " + err).c_str());
    }
    cc.CounterAdd("whisper.segments_in", 1);

    if (chunk.has_non_finite || chunk.mono_16k.empty()) {
      cc.CounterAdd("whisper.corrupt_audio", 1);
      if (fail_on_corrupt_audio_) {
        return cc.Fail(chunk.mono_16k.empty()
                           ? "WhisperTranscribe: empty PCM audio segment"
                           : "WhisperTranscribe: corrupt PCM audio contains NaN/Inf");
      }
      if (chunk.mono_16k.empty()) {
        return lmflow::Status::Ok();
      }
      for (float& s : chunk.mono_16k) {
        if (!std::isfinite(s)) s = 0.0f;
      }
    }

    int64_t vad_start_ms = chunk.timestamp_us / 1000;
    pkt.Metadata("vad.start_ms", &vad_start_ms);
    const int64_t audio_ms =
        (static_cast<int64_t>(chunk.mono_16k.size()) * 1000LL) / kWhisperSampleRate;
    int64_t vad_end_ms = vad_start_ms + audio_ms;
    pkt.Metadata("vad.end_ms", &vad_end_ms);
    int64_t seg_idx = run_segment_seq_.fetch_add(1, std::memory_order_relaxed);
    pkt.Metadata("vad.segment_index", &seg_idx);
    double vad_conf = 1.0;
    pkt.Metadata("vad_confidence", &vad_conf);

    StateGuard state_guard(this);
    if (!state_guard.state()) {
      return cc.Fail("WhisperTranscribe: failed to acquire whisper_state");
    }

    whisper_full_params wparams = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    wparams.n_threads = n_threads_;
    wparams.translate = translate_;
    wparams.no_context = no_context_;
    wparams.single_segment = single_segment_;
    wparams.print_special = false;
    wparams.print_progress = false;
    wparams.print_realtime = false;
    wparams.print_timestamps = false;
    wparams.max_tokens = max_tokens_;
    wparams.language = (language_.empty() || language_ == "auto") ? nullptr : language_.c_str();
    wparams.detect_language = false;
    wparams.suppress_blank = true;
    wparams.suppress_nst = true;

    const auto t0 = std::chrono::steady_clock::now();
    const int rc = whisper_full_with_state(
        ctx_, state_guard.state(), wparams, chunk.mono_16k.data(),
        static_cast<int>(chunk.mono_16k.size()));
    const auto t1 = std::chrono::steady_clock::now();
    if (rc != 0) {
      return cc.Fail("WhisperTranscribe: whisper_full_with_state failed");
    }

    const double infer_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double rtf = audio_ms > 0 ? (infer_ms / static_cast<double>(audio_ms)) : 0.0;

    const int n_segments = whisper_full_n_segments_from_state(state_guard.state());
    std::string combined_text;
    double no_speech_prob = 0.0;
    int64_t first_t0_ms = vad_start_ms;
    int64_t last_t1_ms = vad_end_ms;

    for (int i = 0; i < n_segments; ++i) {
      const char* raw_text = whisper_full_get_segment_text_from_state(state_guard.state(), i);
      if (raw_text) {
        const std::string piece = TrimWhitespace(raw_text);
        if (!piece.empty()) {
          if (!combined_text.empty()) combined_text.push_back(' ');
          combined_text += piece;
        }
      }
      const int64_t seg_t0_ms =
          vad_start_ms + whisper_full_get_segment_t0_from_state(state_guard.state(), i) * 10LL;
      const int64_t seg_t1_ms =
          vad_start_ms + whisper_full_get_segment_t1_from_state(state_guard.state(), i) * 10LL;
      if (i == 0) first_t0_ms = seg_t0_ms;
      last_t1_ms = std::max(last_t1_ms, seg_t1_ms);
      no_speech_prob = std::max<double>(
          no_speech_prob,
          whisper_full_get_segment_no_speech_prob_from_state(state_guard.state(), i));
    }

    std::string payload;
    if (output_format_ == "text") {
      char prefix[64];
      std::snprintf(prefix, sizeof(prefix), "[%lld-%lld ms] ",
                    static_cast<long long>(first_t0_ms),
                    static_cast<long long>(last_t1_ms));
      payload = std::string(prefix) + combined_text;
    } else {
      const std::string esc_lang = JsonEscape(language_);
      const std::string esc_text = JsonEscape(combined_text);
      char header[512];
      std::snprintf(
          header, sizeof(header),
          "{\"segment_index\":%lld,\"ts_us\":%lld,\"start_ms\":%lld,\"end_ms\":%lld,"
          "\"audio_ms\":%lld,\"infer_ms\":%.2f,\"rtf\":%.4f,\"vad_confidence\":%.4f,"
          "\"whisper_segments\":%d,\"no_speech_prob\":%.4f,\"language\":\"",
          static_cast<long long>(seg_idx),
          static_cast<long long>(chunk.timestamp_us),
          static_cast<long long>(first_t0_ms),
          static_cast<long long>(last_t1_ms),
          static_cast<long long>(audio_ms),
          infer_ms, rtf, vad_conf, n_segments, no_speech_prob);
      payload = std::string(header) + esc_lang + "\",\"text\":\"" + esc_text + "\"}";
    }

    lmflow::Packet out = lmflow::Packet::FromStr(payload.c_str());
    out.SetMetadata("whisper.text", combined_text.c_str());
    out.SetMetadata("whisper.language", language_.c_str());
    out.SetMetadata("whisper.segment_count", static_cast<int64_t>(n_segments));
    out.SetMetadata("whisper.audio_ms", audio_ms);
    out.SetMetadata("whisper.infer_ms", infer_ms);
    out.SetMetadata("whisper.rtf", rtf);
    out.SetMetadata("whisper.no_speech_prob", no_speech_prob);
    out.SetMetadata("vad.start_ms", first_t0_ms);
    out.SetMetadata("vad.end_ms", last_t1_ms);
    out.At(pkt.Timestamp() >= 0 ? pkt.Timestamp() : 0);

    cc.CounterAdd("whisper.transcripts_out", 1);
    cc.CounterAdd("whisper.audio_ms_total", audio_ms);
    cc.CounterAdd("whisper.infer_ms_total", static_cast<int64_t>(std::llround(infer_ms)));
    cc.Emit(0, std::move(out));
    return lmflow::Status::Ok();
  }

  lmflow::Status Shutdown(lmflow::Context& /*cc*/) override {
    ReleaseModel();
    return lmflow::Status::Ok();
  }

 private:
  class StateGuard {
   public:
    explicit StateGuard(WhisperTranscribe* owner) : owner_(owner) {
      std::lock_guard<std::mutex> lk(owner_->state_mu_);
      if (!owner_->state_pool_.empty()) {
        state_ = owner_->state_pool_.back();
        owner_->state_pool_.pop_back();
      } else {
        state_ = whisper_init_state(owner_->ctx_);
      }
    }
    ~StateGuard() {
      if (state_) {
        std::lock_guard<std::mutex> lk(owner_->state_mu_);
        owner_->state_pool_.push_back(state_);
      }
    }
    whisper_state* state() const { return state_; }

   private:
    WhisperTranscribe* owner_;
    whisper_state* state_ = nullptr;
  };

  void ReleaseModel() {
    {
      std::lock_guard<std::mutex> lk(state_mu_);
      for (whisper_state* st : state_pool_) {
        if (st) whisper_free_state(st);
      }
      state_pool_.clear();
    }
    if (ctx_) {
      whisper_free(ctx_);
      ctx_ = nullptr;
    }
  }

  std::string model_path_;
  std::string language_ = "en";
  std::string output_format_ = "json";
  int n_threads_ = 4;
  int max_tokens_ = 0;
  int default_sample_rate_ = kWhisperSampleRate;
  bool translate_ = false;
  bool use_gpu_ = false;
  bool single_segment_ = false;
  bool no_context_ = true;
  bool fail_on_corrupt_audio_ = false;

  whisper_context* ctx_ = nullptr;
  std::mutex state_mu_;
  std::vector<whisper_state*> state_pool_;
  std::atomic<int64_t> run_segment_seq_{0};
};

}  // namespace lmflow_whisper

#endif  // LMFLOW_WHISPER_TRANSCRIBE_HPP_
