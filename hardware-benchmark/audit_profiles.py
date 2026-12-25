"""Recompute timing statistics from the three archived physical/host profiler CSVs."""
import csv
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
from summarize_results import parse_csv_profile

FILES = {"fp32_cpu": "profile_cpu_fp32.csv", "int8_cpu": "profile_cpu_int8.csv",
         "int8_htp": "profile_htp.csv"}
with (ROOT / "results/comparison.csv").open(newline="") as f:
    rows = {row["mode"]: row for row in csv.DictReader(f)}

for mode, name in FILES.items():
    metrics = parse_csv_profile(ROOT / "results" / name)
    for key, actual in metrics.items():
        expected = float(rows[mode][key]) if rows[mode][key] else None
        if actual is None or expected is None:
            assert actual is expected, (mode, key, actual, expected)
        else:
            assert math.isclose(actual, expected, abs_tol=1e-9, rel_tol=1e-9), (mode, key, actual, expected)
    print(f"{mode:12} {metrics['profiled_inferences']} events | "
          f"{metrics['avg_us']/1000:.3f} ms latency | {metrics['throughput_ips']:.2f} inf/s")
print("All archived timing statistics reproduced.")
