"""Apply an EdgeForm repetition analyzer to a versioned JSONL pose trace."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

from .logic import Analyzer
from .schema import Frame


def _load_3d(trace):
    path = Path(trace).with_name("poses3d.jsonl")
    if not path.is_file():
        raise ValueError(f"3D mode needs {path}: run python -m edgeform.lift3d lift first")
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        rows[row["timestamp_ms"]] = row["joints"]
    return rows


def analyze(trace, exercise, config=None):
    analyzer = Analyzer(exercise, config)
    joints3d = _load_3d(trace) if analyzer.config.view_mode else {}
    with Path(trace).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            try:
                frame = Frame.from_dict(json.loads(line))
                yield analyzer.update(frame, joints3d.get(frame.timestamp_ms))
            except (ValueError, TypeError, KeyError) as error:
                raise ValueError(f"{trace}:{line_number}: {error}") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--exercise", required=True, choices=("squat", "curl"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, help="Analyzer config as a JSON object")
    args = parser.parse_args()
    if args.output.resolve() == args.trace.resolve():
        parser.error("analysis output must be separate from the pose trace")
    temp_path = None
    try:
        config = json.loads(args.config.read_text()) if args.config else None
        count = 0
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                                         dir=args.output.parent, delete=False) as out:
            temp_path = Path(out.name)
            for result in analyze(args.trace, args.exercise, config):
                out.write(json.dumps(result, allow_nan=False) + "\n")
                count += 1
        if not count:
            raise ValueError("Pose trace is empty. Check the video and inference log.")
        os.replace(temp_path, args.output)
    except (ValueError, TypeError, OSError) as error:
        parser.exit(2, f"EdgeForm: {error}\n")
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
