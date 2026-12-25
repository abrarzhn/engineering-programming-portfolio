# Applied AI & Engineering Programming Portfolio

[![Portable verification](https://github.com/abrarzhn/engineering-programming-portfolio/actions/workflows/verify.yml/badge.svg)](https://github.com/abrarzhn/engineering-programming-portfolio/actions/workflows/verify.yml)

Mohammad Abrar Zahin | KAIST, Electrical Engineering & Business and Technology Management

I develop technical systems that connect machine learning, physical hardware and analytical decision-making. This portfolio brings together selected implementations from my KAIST projects and their measured results.

## Project highlights

| Project | Result | Explore |
|---|---|---|
| EdgeForm computer vision | 2.17× squat-processing throughput; 79.94% fewer detector calls across two recordings | [Source and benchmark](edge-ai/README.md) |
| Qualcomm HTP inference | 1.89 ms average latency, 359.03 inferences/s on physical RUBIK Pi 3 | [Profiling code and original timing traces](hardware-benchmark/README.md) |
| Computational imaging | U-Net reconstruction reached 25.17 dB PSNR vs 23.85 dB Wiener filtering | [Notebook](imaging/README.md) |
| VR optics | Calibrated binocular projection and radial distortion correction | [Projection geometry](imaging/vr_optics.py) |
| Wage panel analysis | 15,766 validated person-year observations; pooled and within-person estimates | [Python analysis](econometrics/README.md) |
| Credit-account modelling | Compared binary-choice and censored/selection models using 9,000 accounts | [Model implementation](econometrics/credit-models/README.md) |
| Semiconductor simulation | Scripted a complete 28 nm NMOS process/device simulation | [TCAD deck](semiconductor/28nm_nmos.in) |

### Flagship project: industrial acoustic anomaly detection

My independent [machine-fault detection capstone](https://github.com/abrarzhn/industrial-acoustic-anomaly-detection) achieved 97.83% ROC-AUC and 93.65% standardized partial AUC on a historical official DCASE evaluation cohort of 7,103 recordings. It includes selected ML source, documented experiments and a separately runnable test suite.

## EdgeForm: AI on a physical edge device

I developed and deployed EdgeForm's core vision pipeline on RUBIK Pi 3, including Qualcomm-accelerated inference, personalized movement analysis, adaptive detector scheduling, tracking recovery and verification.

![Measured throughput and detector-invocation counts for EdgeForm](assets/edgeform-benchmark.svg)

The Guarded scheduler reduced calls from 2,059 to 413 across two natural recordings while preserving completed counts and two incomplete attempts. Throughput rose from 10.96 to 23.74 FPS for the squat recording and 13.48 to 21.70 FPS for the curl recording. The comparison uses identical recordings on the same board, excludes camera/display/startup latency, and is based on one run per mode.

[Adaptive scheduler](edge-ai/scheduler.py) · [Native accelerator transport](edge-ai/scheduling/tensor_runtime.py) · [Movement analysis](edge-ai/movement.py) · [Portable demonstration](edge-ai/demo.py)

## Hardware acceleration: quantized model deployment

![QNN latency and throughput across host CPU and board HTP runs](assets/htp-benchmark.svg)

I compiled and deployed a quantized Fashion-MNIST classifier, then verified the physical Qualcomm accelerator run using execution traces, input hashes and output tensors. All three backends processed the same 100 test inputs. The HTP retained 82% top-1 accuracy in this sample. Host CPU and HTP are different hardware and I/O environments, so this is a comparison of measured deployments rather than a same-device speedup.

The published profiler CSVs preserve all 300 NETRUN execution events. Run [audit_profiles.py](hardware-benchmark/audit_profiles.py) to recompute the latency and throughput statistics directly.

## Run the portable verification suite

```bash
python -m pip install -r requirements-review.txt
python scripts/verify.py
```

The suite passed 39 regression tests locally and in GitHub Actions, reproduced all archived timing statistics and checked the optics calculations. It also illustrates personalized movement feedback using synthetic pose traces. It requires neither a physical board nor the original training datasets.

## Implementation scope

The source represents work completed during my degree, with new review-oriented demos and verification entry points clearly identified. The EdgeForm modules showcase my individual contributions; separately developed team interfaces are not included. Historical experiment metrics are identified as such, and course datasets, private recordings, model weights and proprietary SDK libraries are not redistributed. Individual project pages describe any specialized dependencies.
