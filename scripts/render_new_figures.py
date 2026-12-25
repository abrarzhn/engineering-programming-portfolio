"""Render the new historical evidence charts from checked-in data."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.size":10,"font.family":"DejaVu Sans","svg.fonttype":"none",
                     "axes.spines.top":False,"axes.spines.right":False,"axes.labelcolor":"#334155",
                     "xtick.color":"#475569","ytick.color":"#475569"})
with (ROOT/"llm-prefill/results/expected_summary.csv").open() as f:
    rows=list(csv.DictReader(f))
fig,ax=plt.subplots(figsize=(9,4.1),layout="constrained")
for build,color,label in [("task0","#087e8b","Self-prepared DLC · ARN 64"),("supplied","#b35a15","Supplied DLC · inferred 128")]:
    a=[r for r in rows if r["build"]==build]
    x=np.array([int(r["tokens"]) for r in a]); y=np.array([float(r["median_s"]) for r in a])
    hi=np.array([float(r["max_s"]) for r in a]); lo=np.array([float(r["min_s"]) for r in a])
    ax.errorbar(x,y,yerr=[y-lo,hi-y],fmt="o-",lw=1.8,capsize=4,color=color,label=label)
ax.set(xlabel="Actual prompt tokens reported by Genie",ylabel="Query TTFT (seconds)",ylim=(0,1.48))
ax.set_title("A few tokens can add an entire prefill step",loc="left",fontsize=15,fontweight="bold")
ax.legend(loc="upper left",frameon=False)
ax.grid(axis="y",alpha=.18)
fig.savefig(ROOT/"assets/llm-ttft.svg");plt.close(fig)

r=json.loads((ROOT/"tuition-earnings/outputs/tables/final_results.json").read_text())
fig,(a,b)=plt.subplots(1,2,figsize=(10,3.8),gridspec_kw={"width_ratios":[1.45,1]},layout="constrained")
models=[r["path"][0],r["path"][1],r["path"][2],r["path"][3],r["fields"]["exploratory"]]
names=["Raw","Add sector","Add composition","Add state effects","Richer fields"]
y=np.arange(len(models)); co=np.array([m["estimate"] for m in models]);lo=np.array([m["ci_low"] for m in models]);hi=np.array([m["ci_high"] for m in models])
for i in range(len(y)):
    a.errorbar(co[i],i,xerr=[[co[i]-lo[i]],[hi[i]-co[i]]],fmt="o",color="#087e8b" if i==3 else "#667085",capsize=3)
    a.text(hi[i]+.008,i,f"{co[i]:.3f}",va="center",fontsize=9)
a.axvline(0,color="#94a3b8",lw=1);a.set(yticks=y,yticklabels=names,ylim=(4.6,-.6),xlim=(-.08,.49),xlabel="Tuition elasticity (95% HC3 CI)")
a.set_title("Conditional association",loc="left",fontweight="bold");a.grid(axis="x",alpha=.18)
names=["Controls only","+ sticker tuition","+ net price"]
v=[r["prediction"]["common"][k]["cv_rmse"] for k in ["controls","sticker","net"]]
b.scatter(v,np.arange(3),s=70,color=["#087e8b","#667085","#667085"])
for i,z in enumerate(v):b.text(z+.00002,i,f"{z:.6f}",va="center",fontsize=9)
b.set(yticks=np.arange(3),yticklabels=names,ylim=(2.6,-.6),xlim=(.1316,.13265),xlabel="Pooled 5-fold RMSE (log earnings)")
b.set_title("Held-out prediction",loc="left",fontweight="bold");b.grid(axis="x",alpha=.18)
fig.savefig(ROOT/"assets/tuition-earnings.svg");plt.close(fig)

# Measured PSF and the original selected GPU-3 training trace.
import sys
sys.path.insert(0,str(ROOT/"imaging"))
from audit_imaging import verify as imaging_verify
from restoration_demo import run as restoration
psf,trace=imaging_verify()
fig,(a,b)=plt.subplots(1,2,figsize=(8.8,3.6),layout="constrained",gridspec_kw={"width_ratios":[1,1.6]})
a.imshow(psf,cmap="magma",interpolation="nearest")
a.contour(psf,levels=[psf.max()/2],colors="#57f5e9",linewidths=1)
a.set(title="Measured 49 × 49 px PSF",xlabel="Sensor crop column",ylabel="Sensor crop row")
a.text(.02,.02,"Half-max diameter: 10.093 px",transform=a.transAxes,color="white",fontsize=9)
loss=trace["loss"]; steps=trace["update"]
b.semilogy(steps[::4],loss[::4],color="#94a3b8",alpha=.45,lw=.65,label="Batch loss (every 4th update)")
avg=np.convolve(loss,np.ones(50)/50,mode="valid")
b.semilogy(steps[49:],avg,color="#087e8b",lw=1.8,label="50-update mean")
b.set(title="U-Net training: measured camera model",xlabel="Adam update",ylabel="Batch MSE (log scale)")
b.legend(frameon=False,fontsize=8);b.grid(axis="y",alpha=.18)
fig.savefig(ROOT/"assets/imaging-evidence.svg");plt.close(fig)
a0,a1,a2,p0,p1=restoration()
fig,axs=plt.subplots(1,3,figsize=(8.4,3),layout="constrained")
for ax,arr,title in zip(axs,[a0,a1,a2],["Generated resolution target",f"Measured-PSF blur · {p0:.2f} dB",f"Wiener restoration · {p1:.2f} dB"]):
    ax.imshow(arr,cmap="gray",vmin=0,vmax=1);ax.set_title(title,fontsize=10);ax.axis("off")
fig.savefig(ROOT/"assets/imaging-demo.svg");plt.close(fig)
