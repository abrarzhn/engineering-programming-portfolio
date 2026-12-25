# EdgeForm | On-device exercise analysis

I developed and deployed the core computer vision system for EdgeForm on a Qualcomm-powered RUBIK Pi 3 as part of KAIST EE416 (Fall 2026). My work covered accelerated inference, personalized movement analysis, adaptive detector scheduling and tracking recovery.

## Implementation

- `scheduler.py`: timestamped video inference, conditional detector scheduling, tracking and recovery.
- `scheduling/benchmark.py`: native tensor path and Guarded benchmark implementation.
- `scheduling/tensor_runtime.py`: Qualcomm GStreamer tensor transport and validation.
- `movement.py`: rep measurement and reference-based feedback.
- `edgeform/`: stable pose trace schema, angle state machine, detector/pose preprocessing and profiling.
- `counting/`: experimental controlled counting and association components, not a claim of a replacement for the stable release.

## Verified results

The 2026 final project report records matched board runs of fixed and Guarded scheduling on two natural input recordings. The throughput gain depends on input and workload. The complete system's historical event-replay F1 was 0.933 for completed repetitions and 0.800 for incomplete attempts. These are historical regression clips rather than a new blinded test.

![Measured matched-run throughput and detector counts](../assets/edgeform-benchmark.svg)

[Historical performance CSV](results/scheduler_benchmark.csv) · [Interactive-in-terminal movement demonstration](demo.py)

## Portable checks

From this directory, run:

```bash
python -m unittest discover -s tests -p test_movement.py -v
python -m unittest discover -s scheduling -p test_tensor_runtime.py -v
python -m unittest discover -s counting -p 'test_*.py' -v
```

All 32 tests above passed in the portfolio preparation environment. The additional scheduler regression tests require OpenCV and NumPy; they were not run here:

```bash
pip install numpy opencv-python
python -m unittest test_scheduler.py -v
```

Actual HTP inference requires the physical RUBIK Pi 3, a compatible Qualcomm IMSDK / GStreamer and LiteRT setup, and authorized original model assets. The full video pipeline, demo UI, private recordings and models are not redistributed. The code excerpts are not a complete deployable build.

## Technical sources

- YOLO-X: [upstream project](https://github.com/Megvii-BaseDetection/YOLOX).
- HRNet: [upstream project](https://github.com/HRNet/HRNet-Human-Pose-Estimation).
- Qualcomm IMSDK: [GStreamer plugins and examples](https://github.com/qualcomm/gst-plugins-imsdk).
- [COCO keypoint format and data](https://cocodataset.org/#format-data).

These external models/tools are credited and are separately installed, not included here. The selected source is drawn from my contributions to the final system and its stable implementation.
