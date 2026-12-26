# -*- coding: utf-8 -*-
"""
Created on Sun Dec 27 01:18:44 2026

@author: Exaud
"""

import argparse
from config import parser
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
a = parser("plot_bandwidth", __doc__).parse_args()
d = pd.read_csv(a.csv); rng = np.random.default_rng(0)

plt.rcParams.update({"font.family": "serif", 
                     "font.size": 8, 
                     "axes.labelsize": 8,
                     "axes.titlesize": 8, 
                     "xtick.labelsize": 7, 
                     "ytick.labelsize": 7,
                     "pdf.fonttype": 42, 
                     "ps.fonttype": 42, 
                     "mathtext.fontset": "stix"})

COL = {0: "#a00000", 1: "#0000ff", 2: "#207020"}; MK = {0: "s", 1: "o", 2: "^"}
LEVELS = sorted(int(v) for v in d.level.unique())


def red(sw, x, L):
    e = d[(d.sweep == sw) & (d.x == x) & (d.level == L)].pivot(index="episode", columns="mode", values="T")
    r = (100 * (e["optimal"] - e["equal"]) / e["equal"]).values
    bs = [r[rng.integers(0, len(r), len(r))].mean() for _ in range(2000)]
    return r.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


fig, axs = plt.subplots(1, 4, figsize=(7.6, 2.35))
spec = [("W", r"Total bandwidth $W$ (MHz)", "T", "(a)"), ("N", r"Number of trains $N$", "T", "(b)"),
        ("W", r"Total bandwidth $W$ (MHz)", "R", "(c)"), ("N", r"Number of trains $N$", "R", "(d)")]
for ax, (sw, xl, kind, tt) in zip(axs, spec):
    xs = sorted(d[d.sweep == sw].x.unique())
    for L in LEVELS:
        if kind == "T":
            for m, ls in (("equal", "--"), ("optimal", "-")):
                s = d[(d.sweep == sw) & (d.level == L) & (d["mode"] == m)].groupby("x").T.mean()
                ax.plot(s.index, s.values, ls, color=COL[L], marker=MK[L], ms=3, lw=1)
        else:
            r = np.array([red(sw, x, L) for x in xs])
            ax.errorbar(xs, r[:, 0], 
                        yerr=[r[:, 0] - r[:, 1], r[:, 2] - r[:, 0]], 
                        color=COL[L], 
                        marker=MK[L], 
                        ms=3, lw=1, 
                        capsize=1.5,
                        elinewidth=0.6)
            
    ax.set_xlabel(xl) 
    ax.set_title(tt, pad=3)
    ax.set_xticks(xs) 
    ax.set_xticklabels([f"{v:g}" for v in xs]) 
    ax.grid(alpha=0.35, lw=0.4)
    
    if kind == "T":
        ax.set_yscale("log")
        ax.set_ylim(1, 40)
        ax.set_yticks([1, 10]) 
        ax.set_yticklabels(["1", "10"])
        ax.minorticks_off()
        ax.set_ylabel("Mean delay (s)")
    else:
        ax.set_ylabel(r"Delay change of convex allocation (%)")
h = [Line2D([], [], 
            color=COL[L], 
            marker=MK[L], 
            ms=3, lw=1, 
            ls=ls, 
            label=f"L{L}, {n}") for L in LEVELS for ls, n in (("--", "equal"), ("-", "convex"))]

fig.legend(handles=h, loc="lower center", ncol=6, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=2.2)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

fig.savefig(out / "fig_bandwidth.pdf", dpi=a.dpi, bbox_inches="tight")
fig.savefig(out / "fig_bandwidth.png", dpi=a.dpi, bbox_inches="tight")

print("written", out / "fig_bandwidth.pdf", "and .png at", a.dpi, "dpi")
