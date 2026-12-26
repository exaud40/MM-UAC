# -*- coding: utf-8 -*-
"""
Created on Sun Dec 27 01:05:14 2026

@author: Exaud
"""

import argparse
from config import parser
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


a = parser("plot_sweeps", __doc__).parse_args()
d, tm = pd.read_csv(a.sweeps), pd.read_csv(a.time)

plt.rcParams.update({"font.family": "serif", 
                     "font.size": 8, 
                     "axes.labelsize": 8, 
                     "axes.titlesize": 8, 
                     "xtick.labelsize": 7, 
                     "ytick.labelsize": 7,
                     "pdf.fonttype": 42, 
                     "ps.fonttype": 42, 
                     "mathtext.fontset": "stix"
                     })

ORDER = ["M-DDPG", 
         "DBAG", 
         "MM-UAC", 
         "MM-UAC (gamma=0.9)", 
         "MM-UAC w/o migration", 
         "MM-UAC random migration"
         ]

LABEL = {"M-DDPG": "M-DDPG", 
         "DBAG": "DBAG", 
         "MM-UAC": "MM-UAC", 
         "MM-UAC (gamma=0.9)": r"MM-UAC, $\gamma{=}0.9$",
         "MM-UAC w/o migration": "MM-UAC, no migration", 
         "MM-UAC random migration": "MM-UAC, random migration"
         }

ST = {"M-DDPG": ("black", "x", "-"), 
      "DBAG": ("#d98000", "^", "-"), 
      "MM-UAC": ("blue", "o", "-"), 
      "MM-UAC (gamma=0.9)": ("#207020", "s", "--"),
      "MM-UAC w/o migration": ("red", "D", ":"), 
      "MM-UAC random migration": ("#8000c0", "*", "-.")}

KEEP = [m for m in ORDER if m != "M-DDPG"]
n = d.seed.nunique(); tc = stats.t.ppf(0.975, n - 1)
g = d.groupby(["sweep", "x", "method"]).cost.agg(["mean", "std"]).reset_index() 
g["ci"] = tc * g["std"] / np.sqrt(n)
tt = tm.groupby(["method", "task_index"]).cost.mean().reset_index()

SW = [("lam", r"Migration cost weight $\lambda$"),
      ("interval", "Task arrival interval (s)"),
      ("fmec", "MEC processing capability (GHz)")
      ]


def sweep(ax, sw, xl, letter, top):
    s = g[g.sweep == sw]; xs = sorted(s.x.unique())
    for m in (ORDER if top else KEEP):
        p = s[s.method == m].sort_values("x"); c, mk, ls = ST[m]
        if top: ax.plot(p.x, p["mean"], 
                        color=c, 
                        marker=mk, 
                        ls=ls, 
                        ms=3, 
                        lw=1, 
                        label=LABEL[m]
                        )
        else: ax.errorbar(p.x, p["mean"],
                          yerr=p.ci, 
                          color=c,
                          marker=mk,
                          ls=ls, 
                          ms=3, 
                          lw=1, 
                          capsize=1.5, 
                          elinewidth=0.6
                          )
    ax.set_xticks(xs) 
    ax.set_xticklabels([f"{v:g}" for v in xs])
    ax.set_xlabel(xl); ax.set_ylabel("Cost per task")
    ax.set_title(f"({letter})", pad=3)
    
    if top: ax.set_yscale("log") 
    
    ax.set_ylim(10, 2000)
    ax.set_yticks([10, 100, 1000])
    ax.set_yticklabels(["10", "100", "1000"]) 
    ax.minorticks_off()

def inst(ax, letter, top):
    for m in (ORDER if top else KEEP):
        sub = tt[tt.method == m]
        if sub.empty: continue
        v = sub.sort_values("task_index").cost.values
        ma = np.convolve(v, np.ones(5) / 5, mode="valid")
        c, _, ls = ST[m]
        ax.plot(np.arange(len(ma)) + 2, ma, color=c, ls=ls, lw=1.1)
        
    ax.set_xlim(0, 79) 
    ax.set_xlabel("Task index") 
    ax.set_ylabel("Instantaneous cost") 
    ax.set_title(f"({letter})", pad=3)
    if not top: ax.set_ylim(16.5, 20.5)


fig = plt.figure(figsize=(7.4, 5.2)) 
gs = GridSpec(2, 4, figure=fig, hspace=0.42, wspace=0.55, height_ratios=[1.25, 1.0])

LIM = {  # (lower ylim, upper ylim, upper is log)
    "lam": ((17.0, 19.2), (32.5, 35.5), False), 
    "interval": ((16.5, 26.0), (30.0, 1500.0), True), 
    "fmec": ((15.0, 30.0), (30.0, 500.0), True), 
    "inst": ((16.5, 21.0), (21.8, 48.0), False)
    }

top = {}

def broken(cell, key):
    sg = cell.subgridspec(2, 1, height_ratios=[1.0, 1.35], hspace=0.07)
    up, lo = fig.add_subplot(sg[0]), fig.add_subplot(sg[1])
    (l0, l1), (u0, u1), ulog = LIM[key]
    lo.set_ylim(l0, l1); up.set_ylim(u0, u1)
    if ulog: up.set_yscale("log")
    up.spines["bottom"].set_visible(False)
    lo.spines["top"].set_visible(False)
    up.tick_params(bottom=False, labelbottom=False)
    
    kw = dict(marker=[(-1, -0.5), (1, 0.5)], markersize=7, linestyle="none", color="k", mec="k", mew=0.8, clip_on=False)
    up.plot([0, 1], [0, 0], transform=up.transAxes, **kw); lo.plot([0, 1], [1, 1], transform=lo.transAxes, **kw)
    if ulog:
        up.set_yticks([v for v in (30, 100, 300, 1000) if u0 <= v <= u1])
        up.set_yticklabels([str(v) for v in (30, 100, 300, 1000) if u0 <= v <= u1])
        up.minorticks_off()
    return up, lo


def sweep_top(cell, sw, xl, letter):
    up, lo = broken(cell, sw); s = g[g.sweep == sw]; xs = sorted(s.x.unique())
    for m in ORDER:
        p = s[s.method == m].sort_values("x"); c, mk, ls = ST[m]
        for ax in (up, lo): ax.plot(p.x, p["mean"], color=c, marker=mk, ls=ls, ms=3, lw=1, label=LABEL[m], clip_on=True)
    lo.set_xticks(xs) 
    lo.set_xticklabels([f"{v:g}" for v in xs]) 
    lo.set_xlabel(xl)
    lo.set_ylabel("Cost per task") 
    up.set_title(f"({letter})", pad=3)
    for ax in (up, lo): ax.grid(alpha=0.35, lw=0.4)
    top[sw] = lo


def inst_top(cell, letter):
    up, lo = broken(cell, "inst")
    for m in ORDER:
        sub = tt[tt.method == m]
        if sub.empty: continue
        v = sub.sort_values("task_index").cost.values
        ma = np.convolve(v, np.ones(5) / 5, mode="valid") 
        c, _, ls = ST[m]
        for ax in (up, lo): ax.plot(np.arange(len(ma)) + 2, ma, color=c, ls=ls, lw=1.1)
    for ax in (up, lo): ax.set_xlim(0, 79)
    ax.grid(alpha=0.35, lw=0.4)
    lo.set_xlabel("Task index") 
    lo.set_ylabel("Instantaneous cost")
    up.set_title(f"({letter})", pad=3)


axs = np.empty((2, 4), dtype=object)

for k, (sw, xl) in enumerate(SW):
    sweep_top(gs[0, k], sw, xl, "abc"[k]) 
    axs[1, k] = fig.add_subplot(gs[1, k])
    sweep(axs[1, k], sw, xl, "efg"[k], False)
    
inst_top(gs[0, 3], "d"); 
axs[1, 3] = fig.add_subplot(gs[1, 3])
inst(axs[1, 3], "h", False)

for ax in axs[1]: ax.grid(alpha=0.35, lw=0.4)

h, l = top['lam'].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
fig.subplots_adjust(left=0.07, right=0.99, top=0.95, bottom=0.17)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "fig_sweeps.pdf", dpi=a.dpi, bbox_inches="tight");
fig.savefig(out / "fig_sweeps.png", dpi=a.dpi, bbox_inches="tight")

print("written", out / "fig_sweeps.pdf", "and .png at", a.dpi, "dpi")
