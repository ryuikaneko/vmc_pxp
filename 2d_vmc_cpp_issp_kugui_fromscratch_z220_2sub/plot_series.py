#!/usr/bin/env python3
"""Plot independent measurements on the last-100-update averaged parameters."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

PANELS = (
    ("energy_density",r"Energy density $E/N$"),
    ("v_score","V-score"),
    ("m_cdw_squared",r"Squared CDW order $m_{\rm CDW}^2$"),
    ("excitation_density",r"Excitation density $\langle n\rangle$"),
    ("transverse_magnetization",r"Transverse magnetization $\langle X\rangle$"),
    ("m_cdw_signed",r"Signed CDW $2\langle D\rangle/N$"),
)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",type=Path)
    p.add_argument("--out",type=Path,default=Path("convergence.pdf"))
    p.add_argument("--absolute",action="store_true",help="use absolute SR iteration")
    a=p.parse_args()
    with a.csv.open() as f:
        rows=list(csv.DictReader(f))
    groups={}
    for r in rows:
        groups.setdefault(int(r["L"]),[]).append(r)
    if not groups:
        p.error("no data")
    fig,axes=plt.subplots(2,3,figsize=(10.3,5.5),layout="constrained",sharex=True)
    for j,(L,records) in enumerate(sorted(groups.items())):
        records.sort(key=lambda r:int(r["index"]))
        x=[int(r["iteration" if a.absolute else "additional_iterations"]) for r in records]
        idx=[int(r["index"]) for r in records]
        t0=int(records[0]["start_iteration"])
        for ax,(k,ylabel) in zip(axes.flat,PANELS):
            if k=="excitation_density":
                y=[(1-float(r["longitudinal_magnetization"]))/2 for r in records]
                dy=np.array([float(r["longitudinal_magnetization_error"])/2 for r in records])
            else:
                y=[float(r[k]) for r in records]
                dy=np.array([float(r[k+"_error"]) for r in records])
            valid=np.isfinite(dy)
            color=f"C{j}"
            # Avoid interpolating across missing measurement points.
            for q in range(1,len(idx)):
                if idx[q]==idx[q-1]+1:
                    ax.plot(x[q-1:q+1],y[q-1:q+1],color=color,lw=.75)
            ax.plot(x,y,ls="none",marker=("o","s","^","D","v","P")[j%6],ms=3.9,
                    color=color,label=f"L={L} (start {t0})")
            ax.errorbar(np.array(x)[valid],np.array(y)[valid],yerr=dy[valid],
                        ls="none",color=color,lw=.65,capsize=1.5)
            ax.set_ylabel(ylabel)
            ax.grid(alpha=.17)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.ticklabel_format(axis="y",useOffset=False)
    for ax in axes[-1]:
        ax.set_xlabel("SR iteration" if a.absolute else "Additional SR updates")
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=min(len(labels),6),frameon=False)
    fig.suptitle("Square-lattice PXP: measurements on last-100-update averaged parameters")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.out)


if __name__=="__main__":
    main()
