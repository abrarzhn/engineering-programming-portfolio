"""Replay the original Genie query profiles without proprietary SDK or hardware."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
from collections import defaultdict
from dataclasses import dataclass

ROOT = Path(__file__).resolve().parent
BUILDS = {"task0": 27, "supplied": 39}
NAME = re.compile(r"[0-9a-f]{10}_(\w+)_(\d{2})_[0-9a-f]{8}\.json")


@dataclass(frozen=True)
class Trial:
    build: str
    condition: str
    rep: int
    tokens: int
    ttft_us: int


def parse_profile(record: dict) -> Trial:
    """Validate the raw-byte digest, profile kind, query count, units and values."""
    raw = record["profile_text"].encode()
    if hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError("Raw profile digest mismatch")
    match = NAME.fullmatch(record["filename"])
    if not match or record["build"] not in BUILDS:
        raise ValueError("Unknown build or invalid trial filename")
    profile = json.loads(raw)
    if profile["header"]["artifact_type"] != "GENIE_PROFILE":
        raise ValueError("Wrong profile artifact type")
    queries = [e for c in profile["components"] for e in c["events"]
               if e["type"] == "GenieDialog_query"]
    if len(queries) != 1:
        raise ValueError("Expected exactly one Genie query")
    event = queries[0]
    tokens, ttft = event["num-prompt-tokens"], event["time-to-first-token"]
    if tokens["unit"] != "" or ttft["unit"] != "us":
        raise ValueError("Unexpected units")
    for metric in (tokens, ttft):
        if type(metric["value"]) is not int or metric["value"] <= 0:
            raise ValueError("Expected positive integer count/time")
    return Trial(record["build"], match[1], int(match[2]), tokens["value"], ttft["value"])


def read_trials(path: Path) -> list[Trial]:
    rows = [parse_profile(json.loads(line)) for line in path.read_text().splitlines() if line]
    keys = [(r.build, r.condition, r.rep) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate trial")
    for build, expected_n in BUILDS.items():
        subset = [r for r in rows if r.build == build]
        smoke = [r for r in subset if r.condition == "smoke"]
        if len(subset) != expected_n + 1 or len(smoke) != 1 or smoke[0].rep != 1 or smoke[0].tokens != 38:
            raise ValueError("Incomplete sweep or smoke test")
    return rows


def summarize(trials: list[Trial]) -> list[dict]:
    grouped = defaultdict(list)
    for r in trials:
        if r.condition != "smoke":
            grouped[(r.build, r.condition)].append(r)
    rows = []
    for (build, condition), rs in grouped.items():
        if sorted(r.rep for r in rs) != [1, 2, 3] or len({r.tokens for r in rs}) != 1:
            raise ValueError("Incomplete repeats or inconsistent token count")
        times = [r.ttft_us / 1_000_000 for r in rs]
        rows.append(dict(build=build, condition=condition, tokens=rs[0].tokens,
                         median_s=median(times), min_s=min(times), max_s=max(times)))
    return sorted(rows, key=lambda r: (r["build"], r["tokens"]))


def possible_block_sizes(brackets: list[tuple[int, int]]) -> list[int]:
    """For jump k, observe k*u between the lower-inclusive and upper-exclusive count."""
    return [u for u in range(1, max(hi for _, hi in brackets) + 1)
            if all(lo <= k*u < hi for k, (lo, hi) in enumerate(brackets, 1))]


def verify(rows, expected_path):
    with expected_path.open(newline="") as f:
        expected = {(r["build"], r["condition"]): r for r in csv.DictReader(f)}
    if len(rows) != len(expected) or len(expected) != 22:
        raise ValueError("Incomplete condition summaries")
    for row in rows:
        ref = expected.pop((row["build"], row["condition"]))
        if row["tokens"] != int(ref["tokens"]) or any(
            not math.isclose(row[k], float(ref[k]), abs_tol=0.5e-6, rel_tol=0)
            for k in ("median_s", "min_s", "max_s")
        ):
            raise ValueError(f"Archived report disagrees: {row}")
    if expected:
        raise ValueError("Unmatched archived summaries")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, default=ROOT/"results/profiles.jsonl")
    parser.add_argument("--expected", type=Path, default=ROOT/"results/expected_summary.csv")
    args = parser.parse_args()
    trials = read_trials(args.profiles)
    rows = summarize(trials)
    verify(rows, args.expected)
    print("68 SHA-256-verified Genie profiles: 66 trials + 2 smoke tests")
    for build, brackets in {"task0":[(63,68),(126,132),(191,196)],
                            "supplied":[(126,132),(255,261),(380,387)]}.items():
        by_token = {r["tokens"]:r for r in rows if r["build"] == build}
        print(f"{build}: {len(by_token)} conditions")
        for lo, hi in brackets:
            delta = by_token[hi]["median_s"]-by_token[lo]["median_s"]
            print(f"  {lo:3}-{hi:3} tokens: +{delta*1e3:.3f} ms median TTFT")
        print("  integer block candidates:", possible_block_sizes(brackets))
    print("All 22 report rows reproduced (median, minimum, maximum, and token count).")


if __name__ == "__main__":
    main()
