"""Verify the portable core algorithms and reproduce archived timing statistics."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STEPS = [
    ("edge-ai", ["-m", "unittest", "discover", "-s", "tests", "-p", "test_movement.py", "-v"]),
    ("edge-ai", ["-m", "unittest", "discover", "-s", "scheduling", "-p", "test_tensor_runtime.py", "-v"]),
    ("edge-ai", ["-m", "unittest", "discover", "-s", "counting", "-p", "test_*.py", "-v"]),
    ("edge-ai", ["demo.py"]),
    ("hardware-benchmark", ["-m", "unittest", "discover", "-s", "tests", "-v"]),
    ("hardware-benchmark", ["audit_profiles.py"]),
    ("imaging", ["vr_optics.py"]),
]
for directory, args in STEPS:
    subprocess.run([sys.executable, *args], cwd=ROOT / directory, check=True)
