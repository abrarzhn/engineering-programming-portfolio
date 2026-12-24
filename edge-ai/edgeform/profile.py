"""Summarize warm-run latency percentiles and verify CPU/HTP input parity."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics


def checksum(path):
    with path.open("rb") as store:
        result = hashlib.sha256()
        for block in iter(lambda: store.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def metrics(values):
    if not values:
        return None
    values = sorted(map(float, values))
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("Timing values must be finite and nonnegative")
    return {"n": len(values), "p50_ms": statistics.median(values),
            "p95_ms": values[math.ceil(.95 * len(values)) - 1]}


def run_summary(directory):
    config = json.loads((directory / "run.json").read_text())
    for name, key in (("timings.csv", "timings_sha256"), ("poses.jsonl", "trace_sha256")):
        if checksum(directory / name) != config[key]:
            raise ValueError(f"{directory}: {name} hash mismatch")
    with (directory / "timings.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [int(r["frame"]) for r in rows] != list(range(config["frames"])):
        raise ValueError(f"{directory}: missing or duplicated frame timing")
    for name, stage in config.get("stages", {}).items():
        if checksum(directory / f"{name}_gst.log") != stage["log_sha256"]:
            raise ValueError(f"{directory}: {name} Gst log hash mismatch")
        if checksum(directory / f"{name}_gst.csv") != stage["timing_sha256"]:
            raise ValueError(f"{directory}: {name} Gst timing hash mismatch")
    warm = [r for r in rows if r["warmup"] == "0"]
    result = {"id": directory.name, "frames": len(rows), "backend": config["backend_requested"],
              "replay_hash": config["trace_sha256"], "input_hash": config["video_sha256"],
              "model_stage_boundary": config["model_timing_boundary"],
              "pipeline_boundary": config["pipeline_timing_boundary"],
              "pipeline_fps": config.get("end_to_end_fps", config.get("steady_pipeline_fps")),
              "runner_rss_mib": config["runner_peak_rss_bytes"] / 1048576,
              "gst_child_rss_mib": (config.get("gst_child_peak_rss_bytes", 0) / 1048576 or None),
              "htp_partitions": {key: value["delegation_nodes"] for key, value in
                                 config.get("stages", {}).items() if value["delegation_nodes"]},
              "detector": metrics([r["detector_ms"] for r in warm if r["detector_ms"]]),
              "pose": metrics([r["pose_ms"] for r in warm if r["pose_ms"]]),
              "pipeline_frame": metrics([r["pipeline_ms"] for r in warm if r["pipeline_ms"]]),
              "requested_cpu_threads": config["configured_cpu_threads"],
              "video": config["video_name"], "runtime": config["runtime"],
              "platform": config["platform"]}
    return result, config, rows, warm


def compare(left, right):
    output_a, config_a, rows_a, warm_a = left
    output_b, config_b, rows_b, warm_b = right
    keys = ("video_sha256", "detector_sha256", "pose_sha256", "platform", "runtime",
            "model_timing_boundary", "warmup_frames", "person_threshold")
    if any(config_a[k] != config_b[k] for k in keys):
        return None
    if [float(r["timestamp_ms"]) for r in rows_a] != [float(r["timestamp_ms"]) for r in rows_b]:
        raise ValueError("Runs describe the same workload but have different timestamps")
    result = {"a": output_a["id"], "b": output_b["id"],
              "same_backend": output_a["backend"] == output_b["backend"],
              "trace_bytes_equal": config_a["trace_sha256"] == config_b["trace_sha256"]}
    for model in ("detector", "pose"):
        key = f"{model}_input_sha256"
        pairs = [(a, b) for a, b in zip(warm_a, warm_b) if a[key] and b[key]]
        matched = [(a, b) for a, b in pairs if a[key] == b[key]]
        result[model] = {
            "exact_tensor_pairs": len(matched),
            "common_invocations": len(pairs),
            "a_invocations": sum(bool(a[key]) for a in warm_a),
            "b_invocations": sum(bool(b[key]) for b in warm_b),
            "a_matched_latency": metrics([a[f"{model}_ms"] for a, b in matched]),
            "b_matched_latency": metrics([b[f"{model}_ms"] for a, b in matched]),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    results = [run_summary(run) for run in args.runs]
    report = {"runs": [result[0] for result in results],
              "comparisons": [comparison for a, b in itertools.combinations(results, 2)
                              if (comparison := compare(a, b)) is not None]}
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
