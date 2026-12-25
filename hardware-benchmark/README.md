# Qualcomm HTP: quantized inference and execution profiling

KAIST EE416, October 2026. I compiled a quantized ResNet18 Fashion-MNIST classifier for the Qualcomm QCS6490 accelerator on a physical RUBIK Pi 3, executed inference and independently verified the outputs and backend timings.

![Latency and throughput from archived QNN profile events](../assets/htp-benchmark.svg)

| Deployment | Mean latency (ms) | Median (ms) | P95 (ms) | End-to-end throughput (inf/s) | Top-1 accuracy |
|---|---:|---:|---:|---:|---:|
| FP32 host CPU | 49.719 | 47.724 | 58.856 | 15.08 | 82% |
| INT8 host CPU | 106.359 | 90.033 | 158.784 | 7.86 | 81% |
| INT8 physical board HTP | 1.890 | 1.782 | 3.060 | 359.03 | 82% |

All runs used the same 100 seed-42 Fashion-MNIST test inputs. The host was Linux x86_64 and the physical board Linux ARM64. Throughput includes I/O, and no warmup samples were excluded. These are different hardware and I/O environments; this is not a same-device acceleration factor. Accuracy is based on 100 samples and should not be generalized.

## Engineering implementation

- [Host stages](scripts/run_host.py): QAIRT context generation, CPU inference, artifact verification and accelerator deployment packaging.
- [Board runtime](scripts/run_device.sh): physical ARM64 execution, HTP backend, logs, profiling and input provenance.
- [Input and output validation](scripts/lab4_validation.py): tensor dimensions, finite values, sample alignment and ELF architecture.
- [Profiler parser](scripts/summarize_results.py): exact NETRUN event count and mean, percentile, variability and throughput calculations.

The original run verified 100 completed device inferences, 103 matching input/context checksums, and positive accelerator execution profile events. The original QNN profiling logs are included below as CSVs.

## Reproduce the reported timing

```bash
python -m pip install numpy
python hardware-benchmark/audit_profiles.py
```

[Aggregate results](results/comparison.csv) · [FP32 CPU trace](results/profile_cpu_fp32.csv) · [INT8 CPU trace](results/profile_cpu_int8.csv) · [INT8 HTP trace](results/profile_htp.csv)

Seven local validation/parser tests pass; the new audit independently recomputes all archived timing statistics. Complete physical inference additionally needs the authorized model files, QAIRT 2.29 SDK and compatible physical hardware.
