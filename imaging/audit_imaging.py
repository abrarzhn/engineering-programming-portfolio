"""Audit historical measured optics artifacts; no training or private images required."""
from pathlib import Path
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parent/"results"


def verify(root=ROOT):
    m=json.loads((root/"measured_metrics.json").read_text())
    psf=np.loadtxt(root/"measured_psf.csv",delimiter=",")
    trace=np.genfromtxt(root/"training_trace.csv",delimiter=",",names=True)
    refresh=np.genfromtxt(root/"noise_refresh.csv",delimiter=",",names=True)
    assert psf.shape==(49,49) and np.isfinite(psf).all() and (psf>=0).all()
    np.testing.assert_allclose(psf.sum(),1,atol=1e-10)
    area=int((psf>psf.max()/2).sum())
    assert area==m["psf_area_px2"]
    diameter=2*math.sqrt(area/math.pi)
    np.testing.assert_allclose([diameter,diameter*6.2],[m["psf_diameter_px"],m["psf_diameter_um"]])
    np.testing.assert_array_equal(trace["update"],np.arange(1,m["steps"]+1))
    assert len(trace)==3000 and np.isfinite(trace["loss"]).all()
    assert np.isfinite(trace["learning_rate"]).all() and (trace["learning_rate"]>0).all()
    np.testing.assert_allclose([trace["loss"][:50].mean(),trace["loss"][-50:].mean()],
                               [m["first_50_mean"],m["last_50_mean"]],rtol=1e-10)
    np.testing.assert_array_equal(refresh["update"],np.arange(1,3001,200))
    assert len(set(refresh["seed"]))==15
    fine=np.genfromtxt(root/"fine_wiener_sweep.csv",delimiter=",",names=True)
    coarse=np.genfromtxt(root/"coarse_wiener_sweep.csv",delimiter=",",names=True)
    assert len(fine)==65 and len(coarse)==73
    idx=int(fine["psnr_db"].argmax())
    assert 0<idx<len(fine)-1
    np.testing.assert_allclose([fine["K"][idx],fine["psnr_db"][idx]],
                               [m["best_simulated_K"],m["best_simulated_psnr"]])
    print(f"Measured PSF: {area} half-maximum pixels, diameter {diameter:.3f} px")
    print(f"Training log: {len(trace)} updates; first/last 50 mean MSE {trace['loss'][:50].mean():.6f}/{trace['loss'][-50:].mean():.6f}")
    print("Wiener parameter sweep, PSF normalization and historical training records verified.")
    print("Archived test-scene PSNR (not recomputed without scene and weights):",m["palace_psnr"])
    return psf,trace


if __name__=="__main__":
    verify()
