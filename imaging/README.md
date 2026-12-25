# Computational Imaging and VR Optics

KAIST EE405, Fall 2026.

## Computational imaging

The original imaging lab measured the camera point-spread function (PSF), applied inverse and Wiener deconvolution, swept the Wiener regularization parameter, and trained a small U-Net using a measured camera model. The final verified notebook recorded:

| Result | Value |
|---|---:|
| Measured PSF equivalent-area diameter | 10.093 px |
| Equivalent sensor diameter | 62.57 µm |
| Neural network optimization | 3,000 Adam updates |
| Unseen test scene blurred PSNR | 21.15 dB |
| Wiener restoration PSNR | 23.85 dB |
| U-Net restoration PSNR | 25.17 dB |

[Selected original implementation cells](computational_imaging_excerpts.ipynb) retain the completed code for inverse/Wiener filtering, measured-PSF estimation, the optimization loop and evaluation. The provided course toolbox and image/training data are omitted, so this notebook is an inspectable code excerpt rather than a self-contained training run. The U-Net architecture was provided by the course toolbox; the training and analysis workflow is the implementation demonstrated here.

![Measured point-spread function and archived U-Net training trajectory](../assets/imaging-evidence.svg)

### Review the real measurement and training artifacts

The [49 × 49 measured PSF](results/measured_psf.csv), [3,000-update loss and learning-rate trace](results/training_trace.csv), [noise refresh schedule](results/noise_refresh.csv), [coarse](results/coarse_wiener_sweep.csv) and [fine](results/fine_wiener_sweep.csv) Wiener sweeps, and [GPU-3 experiment metrics](results/measured_metrics.json) come from the final verified lab run. No course-provided images are redistributed.

```bash
python audit_imaging.py
python restoration_demo.py
python -m unittest discover -s tests -v
```

The audit freshly recomputes PSF half-maximum area and diameter, checks the 3,000 recorded updates, learning rates and refresh schedule, and verifies the optimum of the archived Wiener sweep. Historical image PSNR values are preserved rather than claimed as independently recomputed without the original images and network weights.

![Restoration of a newly generated target using the actual measured point-spread function](../assets/imaging-demo.svg)

The new, clearly separate resolution-target demonstration applies the measured PSF, introduces repeatable Gaussian noise and restores the generated target using the same Wiener formula. On this synthetic target, PSNR increases from 16.20 to 21.65 dB. This is not the historical unseen-scene comparison above.

## VR optics

[VR projection math](vr_optics.py) extracts completed functions for ideal-lens projection, radial distortion, numerical inverse distortion, and stereo geometry from the team's verified submission, with an added standalone configuration and regression demo. It uses the team's measured iPhone 14 screen calibration as an example, not a generic headset model.

```bash
pip install numpy
python vr_optics.py
```

The standalone numerical checks passed during portfolio preparation. The original photographed experiments and teaching graphics toolbox are excluded.
