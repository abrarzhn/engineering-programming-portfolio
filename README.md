# Applied AI & Engineering Programming Portfolio

[![Portable verification](https://github.com/abrarzhn/engineering-programming-portfolio/actions/workflows/verify.yml/badge.svg)](https://github.com/abrarzhn/engineering-programming-portfolio/actions/workflows/verify.yml)

Mohammad Abrar Zahin | KAIST, Electrical Engineering & Business and Technology Management

I develop technical systems that connect machine learning, physical hardware and analytical decision-making. This portfolio brings together selected implementations from my KAIST projects and their measured results.

## Featured live product

[**EdgeBench — interactive inference benchmark analyzer**](https://abrarzhn.github.io/edgebench/) is a standalone, browser-local engineering tool for researchers and ML systems engineers. It imports CSV, QNN profiler data, and Genie JSON/JSONL; compares latency distributions and prompt sweeps; and exports reproducible reports. Includes 366 original historical device measurements and 22 automated tests. [Source and reproducibility](https://github.com/abrarzhn/edgebench).

## Project highlights

| Project | Result | Explore |
|---|---|---|
| EdgeForm computer vision | 2.17× squat-processing throughput; 79.94% fewer detector calls across two recordings | [Source and benchmark](edge-ai/README.md) |
| Embedded LLM deployment | Quantized SmolLM2 on RUBIK Pi 3; 68 original profiles reveal ~187 ms and ~335 ms prefill steps | [Model conversion, timing audit and data](llm-prefill/README.md) |
| Qualcomm HTP inference | 1.89 ms average latency, 359.03 inferences/s on physical RUBIK Pi 3 | [Profiling code and original timing traces](hardware-benchmark/README.md) |
| Computational imaging | U-Net reconstruction reached 25.17 dB PSNR vs 23.85 dB Wiener; measured PSF and 3,000-step training trace | [Code, measurements and runnable restoration](imaging/README.md) |
| VR optics | Calibrated binocular projection and radial distortion correction | [Projection geometry](imaging/vr_optics.py) |
| Tuition and earnings modelling | 1,360 US institutions; robust and clustered inference, matched held-out validation | [Real data, analysis and independent audit](tuition-earnings/README.md) |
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

## Quantized language model deployment

![Measured prompt prefill behavior across two physical-device builds](assets/llm-ttft.svg)

I investigated why small changes in prompt token count produce discrete latency increases. I prepared the model, remapped ONNX cache and attention-mask tensors, compiled a Qualcomm HTP context, deployed it and profiled both builds. The [embedded LLM case study](llm-prefill/README.md) contains 68 original Genie profiles, selected deployment code and a standalone audit that verifies every profile hash and reproduces all 22 experimental conditions.

## Computational imaging and data analysis

[Measured camera PSF and GPU training trace](imaging/README.md) support the optics work, alongside a new runnable restoration demonstration. The [tuition and earnings study](tuition-earnings/README.md) publishes original Python modelling code, public institutional data, results and an independent QR-based regression audit. The study is team work and its estimates are associational, not causal.

## Run the portable verification suite

```bash
python -m pip install -r requirements-review.txt
python scripts/verify.py
```

The suite exercises 47 regression tests and 155 independent real-data numerical checks. It recomputes the archived hardware timing statistics, verifies the original LLM profiling records, checks measured optical artifacts and evaluates analytical code. It also includes explicitly labeled synthetic demonstrations. No physical board, original camera images, proprietary SDK or training weights are required.

## Implementation scope

The source represents work completed during my degree, with new review-oriented demos and verification entry points clearly identified. The EdgeForm modules showcase my individual contributions; separately developed team interfaces are not included. Historical experiment metrics are identified as such, and course datasets, private recordings, model weights and proprietary SDK libraries are not redistributed. Individual project pages describe any specialized dependencies.
