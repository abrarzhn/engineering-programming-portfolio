# Engineering Programming Portfolio

Mohammad Abrar Zahin | KAIST, B.S. Electrical Engineering and Business & Technology Management

Selected technical implementations from university projects, spanning embedded AI, computer vision, computational optics, applied statistics and semiconductor simulation. Each project below includes actual code from the original work, not just a project description.

## Featured projects

| Project | Selected result | Code |
|---|---|---|
| EdgeForm: embedded exercise analysis | 2.17× matched squat throughput; 79.94% fewer detector calls across two natural recordings | [Edge AI](edge-ai/) |
| Computational imaging | Measured point-spread function; U-Net reconstruction 25.17 dB PSNR vs. 23.85 dB Wiener filtering | [Imaging notebook](imaging/computational_imaging_excerpts.ipynb) |
| VR optics and stereo projection | Calibrated lens projection and radial predistortion; numerical checks of projection geometry | [VR projection](imaging/vr_optics.py) |
| Econometric panel analysis | Checked 15,788 person-years and retained 15,766 valid observations; robust and clustered regression, within-person estimation | [Panel analysis](econometrics/panel_analysis.py) |
| 28 nm NMOS simulation | Scripted 2D process fabrication, transistor structure, and electrical sweeps | [TCAD deck](semiconductor/28nm_nmos.in) |

My separate [industrial acoustic anomaly detection capstone](https://github.com/abrarzhn/industrial-acoustic-anomaly-detection) contains the machine-fault detection implementation, evaluation evidence and portable tests. Its frozen system reached 97.83% ROC-AUC on a historical DCASE official evaluation cohort.

## EdgeForm: AI that runs on an edge device

EdgeForm uses a person detector and pose estimator on the Qualcomm HTP accelerator of a physical RUBIK Pi 3. A confidence-aware CPU pipeline tracks the ROI, counts movements, measures range and tempo, and compares later repetitions with a personal reference.

The project's adaptive detector schedule was compared with fixed inference on identical recordings on the same board. The system retained the same completed counts and two incomplete attempts while substantially reducing detector work.

| Recorded movement | Fixed FPS | Guarded FPS | Fixed detector calls | Guarded calls |
|---|---:|---:|---:|---:|
| Squat | 10.96 | 23.74 | 712 | 143 |
| Curl | 13.48 | 21.70 | 1,347 | 270 |

The benchmark excludes startup, display, network and camera latency. Each mode ran once per recording; this is a controlled engineering result, not a general live-camera or medical claim.

[Scheduler](edge-ai/scheduler.py) · [Accelerator benchmark](edge-ai/scheduling/benchmark.py) · [Tensor transport](edge-ai/scheduling/tensor_runtime.py) · [Movement analysis](edge-ai/movement.py) · [Verification checks](edge-ai/README.md)

## Scope and attribution

This is a curated portfolio of completed work. It excludes course-provided starter toolboxes, proprietary teaching datasets, pretrained weights, private footage and course materials. Code that depends on those materials is explicitly identified. The numerical results are from the documented original project runs; they are not represented as fresh end-to-end reproductions here.

EdgeForm was a KAIST Team 10 project. I was the primary system developer, technical lead and final deliverables lead, responsible for the core vision pipeline, physical deployment, movement analysis, scheduling and verification. The team also developed other components, including the 3D visualization and coach; those are not included as standalone individual work here. Generative AI assisted with implementation, debugging, evaluation and documentation. The other projects are coursework implementations, not claims to have invented standard algorithms.

The repository is provided for portfolio review. Third-party dependencies, algorithms and assets retain their applicable terms.
