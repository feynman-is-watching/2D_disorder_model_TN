#!/usr/bin/env python3
"""Render previously aggregated QFI without loading quimb. Run in the plot env."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

COLORS = ("#405e89", "#1f998f", "#8261a8", "#d99017", "#ca3d46")
INK, MID, GRID = "#192942", "#495e76", "#d9e2eb"


def graph(root, L, method):
    series = {}
    for f in (root/"states").glob(f"L{L}_eta*_{method}.npz"):
        with np.load(f, allow_pickle=False) as d:
            series[float(d["eta"])] = {k:d[k] for k in
                ("times","mean_qfi","qfi_of_mean_rho","n_valid","mean_qfi_sem","r")}
    if not series:
        return
    fig, axes = plt.subplots(2,1,figsize=(11,7.7),sharex=True)
    fig.subplots_adjust(left=.076,right=.966,top=.79,bottom=.128,hspace=.43)
    n = sorted(set(len(d["r"]) for d in series.values()))
    nominal = str(n[0]) if len(n)==1 else f"{n[0]}–{n[-1]}"
    incomplete = any(np.any(d["n_valid"]!=len(d["r"])) for d in series.values())
    t = next(iter(series.values()))["times"]
    label = {"loop":"PEPS + LCE", "bp":"PEPS + BP", "dense":"Dense PEPS", "exact":"ED"}[method]
    fig.text(.075,.935,f"Bell-pair phase sensitivity   /   {L} × {L}",fontsize=20,weight="bold",color=INK)
    fig.text(.076,.891,f"{label}     ·     {nominal} realizations per disorder strength     ·     "
              + r"$G=(Z_A+Z_B)/2$" + "     ·     No pulses",fontsize=11,color=MID)
    fig.legend([Line2D([],[],color=COLORS[i%len(COLORS)],lw=2.4,marker="o",ms=4)
                for i in range(len(series))],
               [rf"$\eta = {e:g}$" for e in sorted(series)],ncol=min(6,len(series)),
               bbox_to_anchor=(.065,.875),loc="upper left",frameon=False,fontsize=10)
    for j,(ax,key,title) in enumerate(zip(axes,["mean_qfi","qfi_of_mean_rho"],
            ["A    Mean of the individual QFIs","B    QFI of the averaged density matrix"])):
        for i,e in enumerate(sorted(series)):
            d = series[e]
            c = COLORS[i%len(COLORS)]
            ax.plot(t,d[key], color=c, marker="o",ms=3.7 if len(t)<30 else 2.9,
                    lw=2,alpha=.97,zorder=4)
        ax.set_title(title, loc="left",pad=11,color=INK,fontsize=13,weight="bold")
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(axis="both",length=0,pad=6,colors=MID)
        ax.set_ylabel("AB QFI",color=MID,labelpad=9)
        ax.grid(axis="y",color=GRID,lw=.7,zorder=0)
        ymax = max((v for d in series.values() for v in d[key] if np.isfinite(v)),default=0.)
        upper = max(2.4 if j==0 else .5, np.ceil(1.08*ymax*2)/2)
        ax.set_ylim(-.02*upper,upper)
        if upper>=2.2:
            ax.axhline(2.,color=MID,lw=1.2,ls=(0,(4,4)))
            ax.text(.992,2.04,"Separable bound",ha="right",va="bottom",fontsize=9,
                    color=MID,transform=ax.get_yaxis_transform())
        for mark in np.arange(np.pi/2,t[-1]+1e-8,np.pi/2):
            ax.axvline(mark,ls=":",color="#92a5bb",lw=1)
        if L==16 and 16. in series:
            k = int(np.argmin(abs(t-np.pi/2)))
            value = series[16.][key][k]
            if abs(t[k]-np.pi/2)<1e-8 and np.isfinite(value):
                ax.annotate(f"{value:.3f}",(t[k],value),xytext=(28,0),textcoords="offset points",
                            fontsize=11,color=COLORS[-1],weight="bold",
                            arrowprops={"arrowstyle":"-","color":COLORS[-1]})
    axes[1].set_xlim(t[0]-.018*(t[-1]-t[0]),t[-1]+.01*(t[-1]-t[0]))
    if np.isclose(t[-1],4):
        axes[1].set_xticks([t[0],1,np.pi/2,2,2.5,np.pi,3.5,4],
                           [f"{t[0]:g}","1",r"$\pi/2$","2","2.5",r"$\pi$","3.5","4"])
    axes[1].set_xlabel(r"Evolution time  $Jt$",labelpad=6,color=MID)
    note = f"First saved point at Jt = {t[0]:g}. Lines connect samples. Panels use separate vertical scales."
    if incomplete:
        note += "  See n_valid for missing data."
    fig.text(.076,.025,note,fontsize=9,color=MID)
    fig.savefig(root/f"L{L}_{method}.png",dpi=160,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    p.add_argument("--method",choices=["bp","loop","exact","dense"],default="loop")
    args = p.parse_args()
    sizes = {int(f.name[1:].split("_")[0]) for f in
             (args.results/"states").glob(f"L*_eta*_{args.method}.npz")}
    if not sizes:
        p.error("no results for requested method")
    for L in sorted(sizes):
        graph(args.results,L,args.method)
    print(f"Saved {len(sizes)} {args.method} plots in {args.results}")
