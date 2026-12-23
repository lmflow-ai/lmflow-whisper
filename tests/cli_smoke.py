#!/usr/bin/env python3
"""CTest smoke checks for lmflow-whisper CLI contracts and end-to-end streaming YAML."""
import json
import os
import pathlib
import subprocess
import sys


def test_contracts(cli: str, plugin_dir: str) -> None:
    env = dict(os.environ, LMFLOW_KERNEL_PATH=plugin_dir)
    out = subprocess.check_output(
        [cli, "kernels", "--json", "--contracts"], env=env, text=True
    )
    data = json.loads(out)
    by_name = {k["name"]: k for k in data["kernels"]}
    expected = ("WavAudioSource", "AudioVadGate", "WhisperTranscribe", "TranscriptSink")
    for name in expected:
        assert name in by_name, f"missing kernel {name}: {sorted(by_name)}"
        contract = by_name[name]["contract"]
        assert contract["status"] == "declared", f"{name} contract not declared: {contract}"
    print("cli_whisper_contracts: OK", expected)


def test_pipeline(
    cli: str,
    plugin_dir: str,
    yaml_path: str,
    wav_path: str,
    whisper_model: str,
    vad_model: str,
    out_dir: str,
) -> None:
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    trace_path = out / "whisper.trace.json"
    dot_path = out / "whisper.diag.dot"
    jsonl_path = out / "transcripts.jsonl"
    env = dict(os.environ, LMFLOW_KERNEL_PATH=plugin_dir)

    kv_args = [
        f"wav_path={pathlib.Path(wav_path).as_posix()}",
        "chunk_ms=250",
        "repeat=1",
        "silence_between_ms=0",
        "inject_corrupt_chunk=2",
        "vad_backend=silero",
        f"vad_model_path={pathlib.Path(vad_model).as_posix()}",
        "vad_threshold=0.50",
        "vad_route_threshold=0.50",
        f"whisper_model_path={pathlib.Path(whisper_model).as_posix()}",
        "whisper_language=en",
        "whisper_threads=2",
        "whisper_max_tokens=32",
        "infer_concurrency=1",
        "infer_pool_threads=2",
        "queue_capacity=32",
        "fail_on_corrupt=true",
        f"output_path={jsonl_path.as_posix()}",
    ]

    subprocess.run(
        [cli, "check-config", yaml_path, "--json", "--", *kv_args],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    proc = subprocess.run(
        [
            cli,
            "run",
            yaml_path,
            "--json",
            "--trace",
            str(trace_path),
            "--diag-dot",
            str(dot_path),
            "--",
            *kv_args,
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    res = json.loads(proc.stdout)
    assert res.get("ok") is True, res
    counters = res.get("counters", {})
    assert counters.get("vad.model_loads", 0) == 1, counters
    assert counters.get("whisper.model_loads", 0) == 1, counters
    assert counters.get("vad.corrupt_chunks", 0) == 1, counters
    assert counters.get("vad.speech_segments_out", 0) >= 1, counters
    assert counters.get("whisper.transcripts_out", 0) >= 1, counters
    assert counters.get("transcript.written", 0) >= 1, counters

    assert trace_path.is_file() and trace_path.stat().st_size > 0
    trace_data = json.loads(trace_path.read_text(encoding="utf-8"))
    assert len(trace_data.get("traceEvents", [])) > 0

    assert dot_path.is_file()
    dot_text = dot_path.read_text(encoding="utf-8")
    assert "transcriber" in dot_text and "vad_router" in dot_text

    records = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) >= 1, "expected at least one JSONL transcript record"
    assert "start_ms" in records[0] and "end_ms" in records[0] and "infer_ms" in records[0]
    print(
        f"cli_whisper_pipeline_smoke: OK "
        f"(segments={len(records)}, skipped_corrupt={counters.get('vad.corrupt_chunks')}, "
        f"infer_ms_total={counters.get('whisper.infer_ms_total')})"
    )


def main() -> None:
    mode = sys.argv[1]
    if mode == "contracts":
        test_contracts(sys.argv[2], sys.argv[3])
    elif mode == "pipeline":
        test_pipeline(*sys.argv[2:9])
    else:
        raise SystemExit(f"unknown mode: {mode}")


if __name__ == "__main__":
    main()
