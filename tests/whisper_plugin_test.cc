// whisper_plugin_test.cc — KernelRunner & Graph::Reset() tests for lmflow-whisper.
#include <lmflow/flow.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "audio_vad_gate.hpp"
#include "transcript_sink.hpp"
#include "wav_audio_source.hpp"
#include "whisper_transcribe.hpp"

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                  \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL [line %d]: %s\n", __LINE__, #cond);       \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

#define EXPECT_EQ(a, b)                                                    \
  do {                                                                     \
    const auto _a = (a);                                                   \
    const auto _b = (b);                                                   \
    if (!(_a == _b)) {                                                     \
      std::fprintf(stderr, "FAIL [line %d]: %s != %s\n", __LINE__, #a, #b);\
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

lmflow::Packet MakeToneChunk(size_t frames, int sample_rate, int channels,
                             float amplitude, float freq_hz, int64_t ts_us,
                             bool inject_nan = false) {
  const int64_t shape[2] = {static_cast<int64_t>(frames), static_cast<int64_t>(channels)};
  LMFlowBuffer buf{};
  lmflow::Packet pkt = lmflow::Packet::NewBuffer(2, shape, LMFLOW_DTYPE_F32, &buf);
  auto* dst = static_cast<float*>(buf.data);
  constexpr double kTwoPi = 6.28318530717958647692;
  for (size_t i = 0; i < frames; ++i) {
    const float v = amplitude * static_cast<float>(std::sin(
                                    kTwoPi * freq_hz * static_cast<double>(i) /
                                    static_cast<double>(sample_rate)));
    for (int c = 0; c < channels; ++c) {
      dst[i * static_cast<size_t>(channels) + static_cast<size_t>(c)] = v;
    }
  }
  if (inject_nan && frames > 0) {
    dst[0] = std::numeric_limits<float>::quiet_NaN();
  }
  lmflow_whisper::SetAudioMetadata(pkt, sample_rate, channels);
  pkt.At(ts_us);
  return pkt;
}

void TestEnergyVadGateAndAnnotate() {
  {
    lmflow::KernelRunner runner("AudioVadGate", 1, 1);
    EXPECT_TRUE(runner.set_options_json(
        R"({"vad_backend":"energy","mode":"annotate","threshold":0.50,"energy_threshold":0.02})").ok());
    EXPECT_TRUE(runner.initialize().ok());
    EXPECT_TRUE(runner.begin_run().ok());

    EXPECT_TRUE(runner.add_input(0, MakeToneChunk(12000, 48000, 2, 0.0f, 440.0f, 0)).ok());
    EXPECT_TRUE(runner.process(0).ok());
    auto out0 = runner.try_next(0);
    EXPECT_TRUE(out0.has_value());
    if (out0) {
      LMFlowBuffer b0{};
      EXPECT_TRUE(out0->AsBuffer(&b0));
      EXPECT_EQ(b0.ndim, 2);
      EXPECT_EQ(b0.shape[0], 4000);
      EXPECT_EQ(b0.shape[1], 1);
      double conf0 = 1.0;
      bool sp0 = true;
      EXPECT_TRUE(out0->Metadata("vad_confidence", &conf0));
      EXPECT_TRUE(out0->Metadata("vad_speech", &sp0));
      EXPECT_TRUE(conf0 < 0.50);
      EXPECT_TRUE(!sp0);
    }

    EXPECT_TRUE(runner.add_input(0, MakeToneChunk(4000, 16000, 1, 0.25f, 300.0f, 250000)).ok());
    EXPECT_TRUE(runner.process(250000).ok());
    auto out1 = runner.try_next(0);
    EXPECT_TRUE(out1.has_value());
    if (out1) {
      double conf1 = 0.0;
      bool sp1 = false;
      EXPECT_TRUE(out1->Metadata("vad_confidence", &conf1));
      EXPECT_TRUE(out1->Metadata("vad_speech", &sp1));
      EXPECT_TRUE(conf1 > 0.90);
      EXPECT_TRUE(sp1);
    }

    EXPECT_TRUE(runner.end_run().ok());
    EXPECT_TRUE(runner.shutdown().ok());
  }

  {
    lmflow::KernelRunner runner("AudioVadGate", 1, 1);
    EXPECT_TRUE(runner.set_options_json(
        R"({"vad_backend":"energy","mode":"gate","threshold":0.50,"energy_threshold":0.02,)"
        R"("min_speech_ms":200,"min_silence_ms":300,"speech_pad_ms":64,"fail_on_corrupt_chunk":true})").ok());
    EXPECT_TRUE(runner.initialize().ok());
    EXPECT_TRUE(runner.begin_run().ok());

    EXPECT_TRUE(runner.add_input(0, MakeToneChunk(4000, 16000, 1, 0.2f, 300.0f, 0, true)).ok());
    EXPECT_TRUE(!runner.process(0).ok());

    EXPECT_TRUE(runner.add_input(0, MakeToneChunk(4000, 16000, 1, 0.25f, 300.0f, 250000)).ok());
    EXPECT_TRUE(runner.process(250000).ok());
    EXPECT_TRUE(runner.add_input(0, MakeToneChunk(4000, 16000, 1, 0.25f, 300.0f, 500000)).ok());
    EXPECT_TRUE(runner.process(500000).ok());
    EXPECT_TRUE(runner.add_input(0, MakeToneChunk(8000, 16000, 1, 0.0f, 300.0f, 750000)).ok());
    EXPECT_TRUE(runner.process(750000).ok());

    auto seg1 = runner.try_next(0);
    EXPECT_TRUE(seg1.has_value());
    if (seg1) {
      int64_t dur1 = 0;
      EXPECT_TRUE(seg1->Metadata("vad.duration_ms", &dur1));
      EXPECT_TRUE(dur1 >= 400);
    }

    EXPECT_TRUE(runner.add_input(0, MakeToneChunk(6400, 16000, 1, 0.25f, 300.0f, 1250000)).ok());
    EXPECT_TRUE(runner.process(1250000).ok());
    EXPECT_TRUE(!runner.try_next(0).has_value());

    EXPECT_TRUE(runner.end_run().ok());
    auto seg2 = runner.try_next(0);
    EXPECT_TRUE(seg2.has_value());
    if (seg2) {
      int64_t dur2 = 0;
      EXPECT_TRUE(seg2->Metadata("vad.duration_ms", &dur2));
      EXPECT_TRUE(dur2 >= 300);
    }

    EXPECT_TRUE(runner.shutdown().ok());
  }
}

void TestSileroVadAndWhisperRunner(const std::string& whisper_model,
                                   const std::string& silero_model,
                                   const std::string& jfk_wav) {
  std::vector<lmflow::Packet> chunks;
  {
    lmflow::KernelRunner src("WavAudioSource", 0, 1);
    const std::string opts = "{\"path\":\"" + lmflow_whisper::JsonEscape(jfk_wav) +
                             "\",\"chunk_ms\":500}";
    EXPECT_TRUE(src.set_options_json(opts.c_str()).ok());
    EXPECT_TRUE(src.initialize().ok());
    EXPECT_TRUE(src.begin_run().ok());
    int64_t step = 0;
    while (true) {
      EXPECT_TRUE(src.process(step++).ok());
      auto p = src.try_next(0);
      if (!p.has_value()) break;
      chunks.push_back(std::move(*p));
    }
    EXPECT_TRUE(chunks.size() >= 10);
    EXPECT_TRUE(src.end_run().ok());
    EXPECT_TRUE(src.shutdown().ok());
  }

  std::vector<lmflow::Packet> speech_segments;
  {
    lmflow::KernelRunner vad("AudioVadGate", 1, 1);
    const std::string opts =
        "{\"vad_backend\":\"silero\",\"vad_model_path\":\"" +
        lmflow_whisper::JsonEscape(silero_model) +
        "\",\"mode\":\"gate\",\"threshold\":0.50,\"min_speech_ms\":250,"
        "\"min_silence_ms\":300,\"speech_pad_ms\":150}";
    EXPECT_TRUE(vad.set_options_json(opts.c_str()).ok());
    EXPECT_TRUE(vad.initialize().ok());

    for (int run = 0; run < 2; ++run) {
      EXPECT_TRUE(vad.begin_run().ok());
      std::vector<lmflow::Packet> run_segments;
      EXPECT_TRUE(vad.add_input(0, MakeToneChunk(8000, 16000, 1, 0.0f, 200.0f, 0)).ok());
      EXPECT_TRUE(vad.process(0).ok());
      EXPECT_TRUE(!vad.try_next(0).has_value());

      for (size_t i = 0; i < chunks.size(); ++i) {
        const int64_t ts = static_cast<int64_t>((i + 1) * 500000);
        lmflow::Packet copy = chunks[i].Clone();
        copy.At(ts);
        EXPECT_TRUE(vad.add_input(0, std::move(copy)).ok());
        EXPECT_TRUE(vad.process(ts).ok());
        while (auto out = vad.try_next(0)) {
          run_segments.push_back(std::move(*out));
        }
      }
      EXPECT_TRUE(vad.end_run().ok());
      while (auto out = vad.try_next(0)) {
        run_segments.push_back(std::move(*out));
      }
      EXPECT_TRUE(!run_segments.empty());
      if (run == 0) {
        speech_segments = std::move(run_segments);
      } else {
        EXPECT_EQ(run_segments.size(), speech_segments.size());
      }
    }
    EXPECT_TRUE(vad.shutdown().ok());
  }

  {
    lmflow::KernelRunner w("WhisperTranscribe", 1, 1);
    const std::string opts =
        "{\"model_path\":\"" + lmflow_whisper::JsonEscape(whisper_model) +
        "\",\"language\":\"en\",\"n_threads\":2,\"max_tokens\":32,"
        "\"output_format\":\"json\",\"fail_on_corrupt_audio\":true}";
    EXPECT_TRUE(w.set_options_json(opts.c_str()).ok());
    EXPECT_TRUE(w.initialize().ok());

    for (int run = 0; run < 2; ++run) {
      EXPECT_TRUE(w.begin_run().ok());

      EXPECT_TRUE(w.add_input(0, MakeToneChunk(1600, 16000, 1, 0.1f, 300.0f, 0, true)).ok());
      EXPECT_TRUE(!w.process(0).ok());

      lmflow::Packet seg = speech_segments[0].Clone();
      const int64_t seg_ts = seg.Timestamp();
      EXPECT_TRUE(w.add_input(0, std::move(seg)).ok());
      EXPECT_TRUE(w.process(seg_ts).ok());
      auto out = w.try_next(0);
      EXPECT_TRUE(out.has_value());
      if (out) {
        const char* json_cstr = nullptr;
        EXPECT_TRUE(out->AsStr(&json_cstr) && json_cstr != nullptr);
        const std::string json_str(json_cstr ? json_cstr : "");
        EXPECT_TRUE(json_str.find("\"start_ms\":") != std::string::npos);
        EXPECT_TRUE(json_str.find("\"infer_ms\":") != std::string::npos);
        int64_t audio_ms = 0;
        double infer_ms = -1.0;
        EXPECT_TRUE(out->Metadata("whisper.audio_ms", &audio_ms));
        EXPECT_TRUE(out->Metadata("whisper.infer_ms", &infer_ms));
        EXPECT_TRUE(audio_ms > 0);
        EXPECT_TRUE(infer_ms >= 0.0);
      }

      EXPECT_TRUE(w.end_run().ok());
    }
    EXPECT_TRUE(w.shutdown().ok());
  }
}

void TestGraphResetAndOnErrorSkip(const std::string& whisper_model,
                                  const std::string& silero_model,
                                  const std::string& jfk_wav) {
  const std::filesystem::path out_file =
      std::filesystem::temp_directory_path() / "lmflow_whisper_graph_reset_test.jsonl";
  std::error_code ec;
  std::filesystem::remove(out_file, ec);

  std::ostringstream yaml;
  yaml << "executors:\n"
       << "  - name: infer_pool\n"
       << "    type: ThreadPoolExecutor\n"
       << "    num_threads: 2\n"
       << "nodes:\n"
       << "  - name: source\n"
       << "    kernel: WavAudioSource\n"
       << "    output_ports: [raw_audio]\n"
       << "    options:\n"
       << "      path: \"" << lmflow_whisper::JsonEscape(jfk_wav) << "\"\n"
       << "      chunk_ms: 500\n"
       << "      inject_corrupt_chunk_index: 1\n"
       << "  - name: vad\n"
       << "    kernel: AudioVadGate\n"
       << "    input_ports: [raw_audio]\n"
       << "    output_ports: [vad_speech]\n"
       << "    on_error: skip\n"
       << "    options:\n"
       << "      vad_backend: silero\n"
       << "      vad_model_path: \"" << lmflow_whisper::JsonEscape(silero_model) << "\"\n"
       << "      mode: gate\n"
       << "      threshold: 0.50\n"
       << "      min_speech_ms: 250\n"
       << "      min_silence_ms: 300\n"
       << "      speech_pad_ms: 150\n"
       << "      fail_on_corrupt_chunk: true\n"
       << "  - name: vad_router\n"
       << "    type: route\n"
       << "    input_ports: [vad_speech]\n"
       << "    output_ports: [routed_speech, routed_silence]\n"
       << "    mode: first\n"
       << "    unmatched: routed_silence\n"
       << "    routes:\n"
       << "      - { to: routed_speech, when: { metadata: vad_confidence, op: gte, value: 0.50 } }\n"
       << "  - name: transcriber\n"
       << "    kernel: WhisperTranscribe\n"
       << "    executor: infer_pool\n"
       << "    max_in_flight: 2\n"
       << "    on_error: skip\n"
       << "    input_ports: [routed_speech]\n"
       << "    output_ports: [transcript]\n"
       << "    options:\n"
       << "      model_path: \"" << lmflow_whisper::JsonEscape(whisper_model) << "\"\n"
       << "      language: en\n"
       << "      n_threads: 1\n"
       << "      max_tokens: 32\n"
       << "      output_format: json\n"
       << "  - name: sink\n"
       << "    kernel: TranscriptSink\n"
       << "    input_ports: [transcript]\n"
       << "    options:\n"
       << "      output_path: \"" << lmflow_whisper::JsonEscape(out_file.string()) << "\"\n"
       << "  - name: silence_sink\n"
       << "    kernel: SinkKernel\n"
       << "    input_ports: [routed_silence]\n";

  std::unique_ptr<LMFlowGraph, decltype(&lmflow_graph_free)> g(
      lmflow_graph_new(), &lmflow_graph_free);
  EXPECT_TRUE(g != nullptr);
  const std::string yaml_str = yaml.str();
  EXPECT_EQ(lmflow_graph_init_from_yaml(g.get(), yaml_str.c_str()), LMFLOW_OK);

  EXPECT_EQ(lmflow_graph_start(g.get()), LMFLOW_OK);
  EXPECT_EQ(lmflow_graph_wait_done(g.get()), LMFLOW_OK);
  EXPECT_EQ(lmflow_graph_counter_value(g.get(), "vad.model_loads"), 1);
  EXPECT_EQ(lmflow_graph_counter_value(g.get(), "whisper.model_loads"), 1);
  EXPECT_EQ(lmflow_graph_counter_value(g.get(), "vad.corrupt_chunks"), 1);
  const int64_t segs1 = lmflow_graph_counter_value(g.get(), "whisper.transcripts_out");
  EXPECT_TRUE(segs1 >= 1);

  EXPECT_EQ(lmflow_graph_reset(g.get()), LMFLOW_OK);
  EXPECT_EQ(lmflow_graph_start(g.get()), LMFLOW_OK);
  EXPECT_EQ(lmflow_graph_wait_done(g.get()), LMFLOW_OK);
  EXPECT_EQ(lmflow_graph_counter_value(g.get(), "vad.model_loads"), 0);
  EXPECT_EQ(lmflow_graph_counter_value(g.get(), "whisper.model_loads"), 0);
  EXPECT_EQ(lmflow_graph_counter_value(g.get(), "vad.corrupt_chunks"), 1);
  const int64_t segs2 = lmflow_graph_counter_value(g.get(), "whisper.transcripts_out");
  EXPECT_EQ(segs2, segs1);

  std::ifstream in(out_file);
  std::string line;
  int64_t lines = 0;
  while (std::getline(in, line)) {
    if (!line.empty()) ++lines;
  }
  EXPECT_EQ(lines, segs2);
  std::filesystem::remove(out_file, ec);
}

}  // namespace

namespace lmflow_whisper {
LMFLOW_REGISTER_KERNEL(WavAudioSource);
LMFLOW_REGISTER_KERNEL(AudioVadGate);
LMFLOW_REGISTER_KERNEL(WhisperTranscribe);
LMFLOW_REGISTER_KERNEL(TranscriptSink);
}  // namespace lmflow_whisper

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "Usage: %s <whisper_model.bin> <silero_vad.bin> <sample.wav>\n",
                 argv[0]);
    return 2;
  }
  TestEnergyVadGateAndAnnotate();
  TestSileroVadAndWhisperRunner(argv[1], argv[2], argv[3]);
  TestGraphResetAndOnErrorSkip(argv[1], argv[2], argv[3]);

  if (g_failures > 0) {
    std::fprintf(stderr, "whisper_plugin_test: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("whisper_plugin_test: ALL PASSED\n");
  return 0;
}
