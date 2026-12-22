#!/usr/bin/env python3
"""Reproducible latency, RTF, and peak RSS benchmark via lmflow run --json --trace --diag-dot."""
import argparse
import json
import os
import pathlib
import platform
import subprocess
import sys
import time
from typing import Any


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = int(round((pct / 100.0) * (len(ordered) - 1)))
    return ordered[max(0, min(idx, len(ordered) - 1))]


def run_with_peak_rss(cmd: list[str], env: dict[str, str]) -> tuple[str, float, float]:
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert proc.stdout is not None and proc.stderr is not None
    if hasattr(os, "wait4"):
        stdout = proc.stdout.read()
        stderr = proc.stderr.read()
        _, status, rusage = os.wait4(proc.pid, 0)
        rc = os.waitstatus_to_exitcode(status)
        peak_rss_mb = (
            rusage.ru_maxrss / (1024.0 * 1024.0)
            if sys.platform == "darwin"
            else rusage.ru_maxrss / 1024.0
        )
    else:
        stdout, stderr = proc.communicate()
        rc = proc.returncode
        peak_rss_mb = 0.0
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}\nSTDERR:\n{stderr}")
    return stdout, wall_ms, peak_rss_mb


def parse_trace_node_stats(trace_path: pathlib.Path) -> dict[str, dict[str, float]]:
    data = json.loads(trace_path.read_text(encoding="utf-8"))
    by_node: dict[str, list[float]] = {}
    for ev in data.get("traceEvents", []):
        if ev.get("ph") != "X" or ev.get("cat") != "process" or "dur" not in ev:
            continue
        name = ev.get("name", "unknown")
        by_node.setdefault(name, []).append(float(ev["dur"]) / 1000.0)
    stats: dict[str, dict[str, float]] = {}
    for name, durs in sorted(by_node.items()):
        stats[name] = {
            "count": len(durs),
            "p50_ms": round(percentile(durs, 50.0), 3),
            "p95_ms": round(percentile(durs, 95.0), 3),
            "max_ms": round(max(durs), 3),
        }
    return stats


def run_profile(
    name: str,
    cli: str,
    plugin_dir: str,
    yaml_path: str,
    wav_path: str,
    whisper_model: str,
    vad_model: str,
    out_dir: pathlib.Path,
    repeat: int,
    infer_concurrency: int,
    infer_pool_threads: int,
    whisper_threads: int,
    max_tokens: int,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / f"{name}.trace.json"
    dot_path = out_dir / f"{name}.diag.dot"
    jsonl_path = out_dir / f"{name}.transcripts.jsonl"
    env = dict(os.environ, LMFLOW_KERNEL_PATH=plugin_dir)

    cmd = [
        cli,
        "run",
        yaml_path,
        "--json",
        "--trace",
        str(trace_path),
        "--diag-dot",
        str(dot_path),
        "--",
        f"wav_path={wav_path}",
        "chunk_ms=250",
        f"repeat={repeat}",
        "silence_between_ms=800",
        "inject_corrupt_chunk=-1",
        "vad_backend=silero",
        f"vad_model_path={vad_model}",
        "vad_threshold=0.50",
        "vad_route_threshold=0.50",
        f"whisper_model_path={whisper_model}",
        "whisper_language=en",
        f"whisper_threads={whisper_threads}",
        f"whisper_max_tokens={max_tokens}",
        f"infer_concurrency={infer_concurrency}",
        f"infer_pool_threads={infer_pool_threads}",
        "queue_capacity=32",
        "fail_on_corrupt=true",
        f"output_path={jsonl_path}",
    ]
    stdout, wall_ms, peak_rss_mb = run_with_peak_rss(cmd, env)
    summary = json.loads(stdout)
    assert summary.get("ok") is True, summary
    counters = summary.get("counters", {})
    audio_ms_total = int(counters.get("whisper.audio_ms_total", 0))
    infer_ms_total = int(counters.get("whisper.infer_ms_total", 0))
    records = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seg_infer_ms = [float(r["infer_ms"]) for r in records]
    wall_rtf = (wall_ms / audio_ms_total) if audio_ms_total > 0 else 0.0
    sample_texts = [r["text"] for r in records[:2] if r.get("text")]

    return {
        "profile": name,
        "repeat": repeat,
        "infer_concurrency": infer_concurrency,
        "infer_pool_threads": infer_pool_threads,
        "whisper_threads": whisper_threads,
        "wall_ms": round(wall_ms, 2),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "audio_ms_total": audio_ms_total,
        "infer_ms_total": infer_ms_total,
        "wall_rtf": round(wall_rtf, 4),
        "segments": len(records),
        "segment_infer_p50_ms": round(percentile(seg_infer_ms, 50.0), 2),
        "segment_infer_p95_ms": round(percentile(seg_infer_ms, 95.0), 2),
        "trace_nodes": parse_trace_node_stats(trace_path),
        "sample_texts": sample_texts,
        "trace_path": str(trace_path),
        "diag_dot_path": str(dot_path),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cli", required=True)
    p.add_argument("--plugin-dir", required=True)
    p.add_argument("--yaml", required=True)
    p.add_argument("--wav", required=True)
    p.add_argument("--whisper-model", required=True)
    p.add_argument("--vad-model", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--repeat", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=0)
    args = p.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    cpu_count = os.cpu_count() or 4
    single_threads = min(4, cpu_count)
    parallel_conc = min(4, max(2, cpu_count // 2))
    per_worker_threads = max(1, min(2, cpu_count // parallel_conc))

    results = [
        run_profile(
            name="serial_1x",
            cli=args.cli,
            plugin_dir=args.plugin_dir,
            yaml_path=args.yaml,
            wav_path=args.wav,
            whisper_model=args.whisper_model,
            vad_model=args.vad_model,
            out_dir=out_dir,
            repeat=args.repeat,
            infer_concurrency=1,
            infer_pool_threads=1,
            whisper_threads=single_threads,
            max_tokens=args.max_tokens,
        ),
        run_profile(
            name=f"parallel_{parallel_conc}x",
            cli=args.cli,
            plugin_dir=args.plugin_dir,
            yaml_path=args.yaml,
            wav_path=args.wav,
            whisper_model=args.whisper_model,
            vad_model=args.vad_model,
            out_dir=out_dir,
            repeat=args.repeat,
            infer_concurrency=parallel_conc,
            infer_pool_threads=parallel_conc,
            whisper_threads=per_worker_threads,
            max_tokens=args.max_tokens,
        ),
    ]
    report = {
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": cpu_count,
        },
        "model": pathlib.Path(args.whisper_model).name,
        "vad_model": pathlib.Path(args.vad_model).name,
        "results": results,
    }
    report_path = out_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
