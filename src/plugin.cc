#include <lmflow/plugin.hpp>

#include "audio_vad_gate.hpp"
#include "transcript_sink.hpp"
#include "wav_audio_source.hpp"
#include "whisper_transcribe.hpp"

namespace lmflow_whisper {
LMFLOW_REGISTER_KERNEL(WavAudioSource);
LMFLOW_REGISTER_KERNEL(AudioVadGate);
LMFLOW_REGISTER_KERNEL(WhisperTranscribe);
LMFLOW_REGISTER_KERNEL(TranscriptSink);
}  // namespace lmflow_whisper

LMFLOW_DEFINE_KERNEL_PLUGIN()
