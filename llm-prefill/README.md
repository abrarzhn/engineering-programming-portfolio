# SmolLM2 on a Qualcomm accelerator: locating prefill boundaries

KAIST EE416 · November 2026 · Individual embedded-ML project

I prepared and quantized SmolLM2-360M-Instruct, converted its graph for Qualcomm QNN, built a context binary, deployed it to a physical RUBIK Pi 3, and profiled the runtime. The engineering question: why can a few extra prompt tokens abruptly change perceived latency?

![Original Genie query timing, every condition shown with observed trial range](../assets/llm-ttft.svg)

## What the measurements show

| Build | Observed boundary brackets (actual Genie tokens) | Median jumps |
|---|---|---|
| Self-prepared, configured ARN 64 | 63–68, 126–132, 191–196 | 188.6, 187.1, 187.4 ms |
| Supplied DLC, inferred block 128 | 126–132, 255–261, 380–387 | 334.0, 335.2, 336.4 ms |

Two builds ran on the same physical QCS6490/v68 HTP using Genie 1.10.0. Each experimental condition had three repetitions; the 66 trials were interleaved within their respective sweeps. The self-prepared model used W8A16 mixed-precision AIMET quantization, a 4,096-token context and chosen ARN 64. The supplied model shows a step pattern compatible with exactly one integer block size (128) under the assumed equally spaced boundary model. The measured brackets alone are not a proof of runtime internals. The self-prepared build's known configuration, rather than the brackets alone, establishes ARN 64.

## Build and deployment path

```mermaid
flowchart LR
  A[SmolLM2 360M] --> B[AIMET calibration and quantization]
  B --> C[ONNX + encodings]
  C --> D[KV/cache and mask remap]
  D --> E[QAIRT DLC and HTP context]
  E --> F[Genie on RUBIK Pi 3]
  F --> G[Raw query profiles]
  G --> H[Independent timing audit]
```

- [ONNX KV/cache remapping excerpts](source-excerpts/onnx_kv_remapping.ipynb): preserved head coordinates, causal masks and right-aligned past-cache padding when changing the export ARN.
- [HTP compilation excerpts](source-excerpts/context_compilation.ipynb): constructed the graph-specific configuration, generated and validated one compiled context, and kept the SDK scoped to the workflow.
- [Device profiling excerpts](source-excerpts/device_profiling.ipynb): SSH/SCP deployment, uniquely named prompt/profile artifacts, seeded interleaving and resumable measurements.

These are selected historical implementation cells, not a complete standalone SDK notebook. Original Qualcomm tools, helpers, model assets and proprietary software are not redistributed.

## Reproduce from original data, no board required

```bash
python audit.py
python -m unittest discover -s tests -v
```

The [68 original profiles](results/profiles.jsonl) (66 trials and two smoke tests) preserve each raw profile's exact text and SHA-256. Every digest was checked against the original November 10 submission manifest before publication. The [reported reference summary](results/expected_summary.csv) is separately transcribed from the original independent verification receipt. The audit validates the query count, units, repetition identities, digests, and all 22 condition medians/ranges against that receipt. It also derives the boundary candidates. This is a fresh portable replay of historical measurements, not a fresh board benchmark.

Timing is Genie query TTFT, not command startup, context loading or end-to-end response latency. Three repetitions and one prompt family limit generalization. Temperature and clock variation were not independently controlled. A practical next experiment would test single-token increments near boundaries with multiple topics, interleaved runs and board telemetry.
