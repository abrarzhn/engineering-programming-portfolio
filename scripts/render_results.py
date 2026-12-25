"""Regenerate the matched scheduler and HTP comparison figures from archived CSVs."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"svg.fonttype":"none"})
def format_panel(ax):
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0, colors="#344d61")
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#dfe5eb",linewidth=.8)

with (root/"edge-ai/results/scheduler_benchmark.csv").open(newline="") as f:
    rows=list(csv.DictReader(f))
fig, axes=plt.subplots(1,2,figsize=(10,3.5),facecolor="white")
y=np.arange(len(rows))
for ax, fields, label, lim in zip(axes,[("fixed_fps","guarded_fps"),("fixed_detector_calls","guarded_detector_calls")],
                                 ["Throughput (frames/s)","Detector invocations"],[27,1520]):
    for j, field in enumerate(fields):
        vals=[float(row[field]) for row in rows]
        ys=y+(j-.5)*.33
        ax.barh(ys,vals,height=.29,color=["#92a7bd","#007d80"][j],label=["Fixed","Guarded"][j])
        for pos,value in zip(ys,vals):
            ax.text(value+lim*.025,pos,f"{value:.2f}" if lim==27 else f"{int(value):,}",va="center",fontsize=10,color="#172c40")
    ax.set_yticks(y,[r["movement"] for r in rows])
    ax.invert_yaxis(); ax.set_xlim(0,lim);ax.set_title(label,loc="left",fontweight="bold",fontsize=12); format_panel(ax)
axes[0].legend(loc="lower center",bbox_to_anchor=(.5,-.40),ncol=2,frameon=False)
fig.suptitle("EdgeForm  |  Adaptive inference on RUBIK Pi 3",x=.06,ha="left",fontweight="bold",color="#172c40",fontsize=14)
fig.text(.06,.035,"Fixed and Guarded runs used the same recordings on the same board; one run per mode.",color="#456171",fontsize=9)
fig.subplots_adjust(left=.10,right=.96,top=.73,bottom=.29,wspace=.40)
fig.savefig(root/"assets/edgeform-benchmark.svg",facecolor="white",metadata={"Date":None})

with (root/"hardware-benchmark/results/comparison.csv").open(newline="") as f:
    rows=list(csv.DictReader(f))
labels=["FP32 host CPU","INT8 host CPU","INT8 board HTP"]
fig,axes=plt.subplots(1,2,figsize=(10,3.5),facecolor="white")
for ax,vals,label,lim,fmt in [(axes[0],[float(r["avg_us"])/1000 for r in rows],"Average NetRun latency (ms)",120,".2f"),
                              (axes[1],[float(r["throughput_ips"]) for r in rows],"Throughput including I/O (inf/s)",405,".2f")]:
    ax.barh(range(3),vals,color=["#92a7bd","#92a7bd","#007d80"],height=.58)
    for i,val in enumerate(vals):
        ax.text(val+lim*.02,i,format(val,fmt),va="center",fontsize=10,color="#172c40")
    ax.set_yticks(range(3),labels);ax.invert_yaxis();ax.set_xlim(0,lim)
    ax.set_title(label,loc="left",fontsize=12,fontweight="bold");format_panel(ax)
fig.suptitle("QNN profiling  |  100 matched Fashion-MNIST inputs per backend",x=.06,ha="left",fontweight="bold",fontsize=14,color="#172c40")
fig.text(.06,.035,"Top-1 accuracy: FP32 CPU 82%, INT8 CPU 81%, INT8 HTP 82%. Different hardware and I/O environments.",fontsize=9,color="#456171")
fig.subplots_adjust(left=.18,right=.97,top=.73,bottom=.17,wspace=.65)
fig.savefig(root/"assets/htp-benchmark.svg",facecolor="white",metadata={"Date":None})
