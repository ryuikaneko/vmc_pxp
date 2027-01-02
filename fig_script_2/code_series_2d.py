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
#    ("energy_density",r"Energy density $E/N$",(-0.525,-0.500)),
    ("energy_density","Energy\ndensity",(-0.525,-0.500)),
    ("v_score","V-score",(-1e-10,0.035)),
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
#    plt.rcParams.update({"axes.linewidth":1.2,"pdf.fonttype":42})
    plt.rcParams.update({
        "font.size": 24, "legend.fontsize": 17, "axes.linewidth": 1.8,
        "lines.linewidth": 2.2, "lines.markersize": 12, "pdf.fonttype": 42,
    })
#    fig,axes=plt.subplots(2,1,figsize=(9.0,3.1),sharex=True,
    fig,axes=plt.subplots(2,1,figsize=(13.0,6.0),sharex=True,
                         gridspec_kw={"hspace":0})
    for j,(L,records) in enumerate(sorted(groups.items())):
        records.sort(key=lambda r:int(r["index"]))
        x=[int(r["iteration" if a.absolute else "additional_iterations"]) for r in records]
        idx=[int(r["index"]) for r in records]
        # Use the same color for a given L even if some sizes are absent.
#        color=matplotlib.colormaps["viridis"](float(np.interp(L,[4,14],[.84,.62])))
        color=matplotlib.colormaps["viridis"](float(np.interp(L,[4,14],[.75,.00])))
        for ax,(k,ylabel,ylim) in zip(axes.flat,PANELS):
            y=[float(r[k]) for r in records]
            dy=np.array([float(r[k+"_error"]) if r.get(k+"_error") else np.nan
                         for r in records])
            valid=np.isfinite(dy)
            # Avoid interpolating across missing measurement points.
            for q in range(1,len(idx)):
                if idx[q]==idx[q-1]+1:
#                    ax.plot(x[q-1:q+1],y[q-1:q+1],color=color,lw=1.5)
                    ax.plot(x[q-1:q+1],y[q-1:q+1],color=color,lw=3)
#            ax.plot(x,y,ls="none",marker=("o","s","^","D","v","P")[j%6],ms=6,
#                    mfc="none",mew=1.5,color=color,label=f"L={L}")
            ax.plot(x,y,ls="none",marker=("o","s","^","D","v","P")[j%6],ms=12,
                    mfc="none",mew=3,color=color,label=f"L={L}")
#            ax.errorbar(np.array(x)[valid],np.array(y)[valid],yerr=dy[valid],
#                        ls="none",color=color,lw=1.5,capsize=2.25)
            ax.errorbar(np.array(x)[valid],np.array(y)[valid],yerr=dy[valid],
                        ls="none",color=color,lw=3,capsize=4.5)
            ax.set_ylabel(ylabel)
            ax.grid(alpha=.25)
            ax.set_ylim(*ylim)
            ax.yaxis.set_major_locator(MaxNLocator(4,prune="both"))
            ax.ticklabel_format(axis="y",useOffset=False)
    for i,ax in enumerate(axes):
        ax.tick_params(direction="in",top=True,right=True,length=4,width=1.2,
                       pad=4,labelbottom=(i==len(axes)-1))
        ax.text(0.010, (0.72, 0.85)[i], ("(a)", "(b)")[i],
            transform=ax.transAxes, ha="left", va="top",
            fontsize=24, zorder=10)
    if not a.absolute:
        axes[-1].set_xlim(-150, 2150)
    fig.align_ylabels(axes)
    axes[-1].set_xlabel("SR iteration" if a.absolute else "Additional iterations")
    handles,labels=axes[0].get_legend_handles_labels()
    ncol=min(len(labels),6)
    nrows=(len(labels)+ncol-1)//ncol
    fig.subplots_adjust(left=.12,right=.98,bottom=.16,top=.88-.055*(nrows-1),
                        hspace=0)
#    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.55,.85),
#               ncol=ncol,fontsize=8,columnspacing=1.5,frameon=True,facecolor="white",edgecolor="none",framealpha=1)
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.55,.88),
               ncol=ncol,fontsize=20,columnspacing=1.5,frameon=True,facecolor="white",edgecolor="none",framealpha=1)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.out,bbox_inches="tight",pad_inches=.04)
    plt.close(fig)


if __name__=="__main__":
    main()
