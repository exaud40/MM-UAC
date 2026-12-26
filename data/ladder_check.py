# -*- coding: utf-8 -*-
"""
Created on Sat Dec 26 13:28:08 2026

@author: Exaud
"""

import argparse, csv
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--table", required=True); ap.add_argument("--meta", required=True); ap.add_argument("--boot", type=int, default=4000)
a = ap.parse_args()
z = np.load(a.table)
names = [str(n) for n in z["names"]]
rows = {f"{r['seq']}__{r['key']}": r for r in csv.DictReader(open(a.meta, newline=""))}
ngt = np.array([int(rows[n]["n_gt"]) for n in names])
use = ngt > 0
acc = z["acc"].astype(float)[use]; pay = z["payload_bytes"].astype(float)[use]       # pay[F, (camera, lidar, radar), level]
seq = np.array([n.split("__")[0] for n in names])[use]
useq, inv = np.unique(seq, return_inverse=True)
rng = np.random.default_rng(0)
B = rng.integers(0, len(useq), (a.boot, len(useq)))
cnt = np.bincount(inv, minlength=len(useq)).astype(float)


def boot(v):
    s = np.bincount(inv, weights=v, minlength=len(useq))
    est = v.mean(); bs = s[B].sum(1) / cnt[B].sum(1)
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def f1(mask, ll):
    c = (0 if not mask & 1 else 0) * 9 + ll * 3 + 0
    return acc[:, c, mask]


def nbytes(mask, ll):
    b = pay[:, 1, ll].copy()
    if mask & 1: b += pay[:, 0, 0]
    if mask & 4: b += pay[:, 2, 0]
    return b


print(f"frames with GT: {use.sum()} in {len(useq)} sequences")
print("\nmask lvl | mean F1 [95% CI] | mean bytes")
for m in (2, 3, 6, 7):
    for l in range(3):
        e, lo, hi = boot(f1(m, l))
        print(f"  {m}   L{l} | {e:.3f} [{lo:.3f}, {hi:.3f}] | {nbytes(m, l).mean():10.0f}")
print("\npaired differences (CI by sequence bootstrap)")
for l in (1, 2):
    e, lo, hi = boot(f1(2, l) - f1(2, 0))
    print(f"  LiDAR-only L{l} - L0 : {e:+.3f} [{lo:+.3f}, {hi:+.3f}]   bytes ratio {nbytes(2, l).mean() / nbytes(2, 0).mean():.3f}")
for m in (3, 6, 7):
    for l in range(3):
        e, lo, hi = boot(f1(m, l) - f1(2, l))
        print(f"  mask {m} - LiDAR-only at L{l}: {e:+.3f} [{lo:+.3f}, {hi:+.3f}]   extra bytes {nbytes(m, l).mean() - nbytes(2, l).mean():.0f}")
d = f1(2, 2) - f1(2, 0)
print(f"\nper frame, LiDAR-only L2 vs L0: L2 better {np.mean(d > 0.02):.2f} | tie {np.mean(np.abs(d) <= 0.02):.2f} | L2 worse {np.mean(d < -0.02):.2f}")
