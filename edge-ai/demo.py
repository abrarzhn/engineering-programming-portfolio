"""Demonstrate the original movement-analysis implementation on synthetic pose traces."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "tests"))
from test_movement import synthetic_trace
from movement import analyze_session


def main():
    # First three complete movements establish a reference. The final two are
    # intentionally shallower and slower to illustrate trend-based feedback.
    poses, states = synthetic_trace(minima=(45, 46, 44, 68, 69), slow_reps=(4, 5))
    session = analyze_session(poses, states, "curl")
    profile = session["calibration"]["profile"]
    print("Synthetic pose trace (not a camera or hardware test)")
    print(f"Completed reps: {session['count']}; calibrated ROM: {profile['rom_deg']:.1f} degrees")
    print("rep | ROM (degrees) | duration (ms) | % reference")
    for rep in session["reps"]:
        percent = rep["rom_pct_reference"]
        print(f"{rep['rep']:3} | {rep['rom_deg']:13.1f} | {rep['duration_ms']:13} | "
              f"{'calibration' if percent is None else f'{percent:.1f}%'}")
    print("Detected trends:", ", ".join(w["code"] for w in session["warnings"]))
    assert session["count"] == 5
    assert len(session["warnings"]) == 3


if __name__ == "__main__":
    main()
