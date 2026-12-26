# -*- coding: utf-8 -*-
"""
Created on Sun Dec 27 01:16:47 2026

@author: Exaud
"""

import argparse, csv
from config import parser
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONDS = [(1, 1), (1, 2), (1, 30), (4, 1), (4, 2), (4, 30)]   # (varrho, T^max)
METHODS = ["MM-UAC", "DDPG", "DBAG"]
COLORS = {"MM-UAC": "#0072B2", "DDPG": "#E69F00", "DBAG": "#009E73"}   # colour-blind safe
HATCH = {"MM-UAC": "", "DDPG": "//", "DBAG": ".."}


def load_csv(path):
    d = {m: [None] * len(CONDS) for m in METHODS}
    for r in csv.DictReader(open(path)):
        i = CONDS.index((int(float(r["varrho"])), int(float(r["tmax"]))))
        if r["method"] in d:
            d[r["method"]][i] = tuple(100.0 * float(r[k]) for k in ("rel", "rel_lo", "rel_hi"))   # fractions -> percent
    return d


def main():
    a = parser("plot_online_learning", __doc__).parse_args()
    data = load_csv(a.csv)
    
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42})
    
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    n, w = len(METHODS), 0.26
    x = np.arange(len(CONDS))
    for j, m in enumerate(METHODS):
        mean = np.array([v[0] for v in data[m]]); 
        lo = np.array([v[1] for v in data[m]]); hi = np.array([v[2] for v in data[m]])
        ax.bar(x + (j - (n - 1) / 2) * w, mean, w, yerr=[mean - lo, hi - mean], color=COLORS[m], hatch=HATCH[m],
               edgecolor="black", linewidth=0.4, error_kw=dict(elinewidth=0.6, capsize=1.5, capthick=0.6), label=m)
        
    if a.margin is not None:
        ax.axhline(a.margin, color="black", linestyle="--", linewidth=0.8)
        ax.text(len(CONDS) - 0.55, a.margin + 0.25, f"{a.margin:g}% margin", ha="right", va="bottom", fontsize=6.5)
        
    ax.set_xticks(x)
    ax.set_xticklabels([f"({r},{t})" for r, t in CONDS])
    ax.set_xlabel(r"$(\varrho,\,T^{\max})$") 
    ax.set_ylabel("Excess over best fixed action (%)")
    ax.set_ylim(min(-2.0, min(v[1] for m in METHODS for v in data[m]) - 0.5),
                max(v[2] for m in METHODS for v in data[m]) + 1.5)
    
    ax.yaxis.grid(True, linewidth=0.3, alpha=0.6); 
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, ncol=3, handlelength=1.2, columnspacing=0.8)
    fig.tight_layout(pad=0.3)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_online_learning.pdf") 
    fig.savefig(out / "fig_online_learning.png", dpi=300)
    
    print("saved", out / "fig_online_learning.pdf")


if __name__ == "__main__":
    main()
