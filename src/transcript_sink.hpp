// transcript_sink.hpp — writes timestamped Str transcript packets to JSONL/text file.
#ifndef LMFLOW_WHISPER_TRANSCRIPT_SINK_HPP_
#define LMFLOW_WHISPER_TRANSCRIPT_SINK_HPP_

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

#include <lmflow/flow.hpp>

namespace lmflow_whisper {

class TranscriptSink : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_STR);
  }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    output_path_ = cc.OptionStr("output_path", "");
    print_stderr_ = cc.OptionBool("print_stderr", false);
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context& cc) override {
    CloseFile();
    if (!output_path_.empty()) {
      const std::filesystem::path p(output_path_);
      if (p.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
      }
      out_.open(output_path_, std::ios::out | std::ios::trunc);
      if (!out_) {
        return cc.Fail(("TranscriptSink: failed to open output_path: " + output_path_).c_str());
      }
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    const lmflow::Packet pkt = cc.Input(0);
    const char* line_cstr = nullptr;
    if (!pkt.AsStr(&line_cstr) || !line_cstr) {
      return cc.Fail("TranscriptSink: expected STR packet");
    }
    const std::string line(line_cstr);
    if (out_.is_open()) {
      out_ << line << '\n';
      if (!out_.good()) {
        return cc.Fail("TranscriptSink: write failed");
      }
    }
    if (print_stderr_) {
      std::fprintf(stderr, "[transcript] %s\n", line.c_str());
    }
    cc.CounterAdd("transcript.written", 1);
    return lmflow::Status::Ok();
  }

  lmflow::Status EndRun(lmflow::Context& /*cc*/) override {
    CloseFile();
    return lmflow::Status::Ok();
  }

  lmflow::Status Shutdown(lmflow::Context& /*cc*/) override {
    CloseFile();
    return lmflow::Status::Ok();
  }

 private:
  void CloseFile() {
    if (out_.is_open()) {
      out_.flush();
      out_.close();
    }
  }

  std::string output_path_;
  bool print_stderr_ = false;
  std::ofstream out_;
};

}  // namespace lmflow_whisper

#endif  // LMFLOW_WHISPER_TRANSCRIPT_SINK_HPP_
