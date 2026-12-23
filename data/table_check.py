# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 20:31:35 2026

@author: Exaud
"""
import argparse, csv, json
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--table", required=True); ap.add_argument("--meta", required=True)
ap.add_argument("--gt", default=None, help="optional gt json: restrict to frames with >=1 box")
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
z = np.load(a.table)
names = [str(n) for n in z["names"]]
grp = {f"{r['seq']}__{r['key']}": r["group"] for r in csv.DictReader(open(a.meta, newline=""))}
acc = z["acc"].astype(float)[:, :, [2, 3, 6, 7]].reshape(len(names), -1)
seq = np.array([n.split("__")[0] for n in names])
g = np.array([grp[n] for n in names])
use = np.ones(len(names), bool)
if a.gt:
    gt = json.load(open(a.gt))
    use = np.array([len(gt[n]) > 0 for n in names])
rows = []
for s in sorted(set(seq)):
    m_s = (seq == s) & use
    if not m_s.any():
        continue
    gg = g[np.where(seq == s)[0][0]]
    out_g = use & (g != gg)
    peers = use & (g == gg) & (seq != s)
    glob = int(np.argmax(acc[out_g].mean(0)))
    scene = int(np.argmax(acc[peers].mean(0))) if peers.any() else None
    rows.append((s, gg, int(m_s.sum()), acc[m_s, glob].sum(), None if scene is None else acc[m_s, scene].sum(),
                 acc[m_s].mean(0).max() * m_s.sum(), glob, scene))
    
print(f"sequences with usable frames: {len(rows)}; with a same-scene peer sequence: {sum(r[4] is not None for r in rows)}")
R = [r for r in rows if r[4] is not None]
n = np.array([r[2] for r in R], float)
G, S, O = (np.array([r[k] for r in R], float) for k in (3, 4, 5))
rng = np.random.default_rng(0)


def bsum(v):
    bs = []
    for _ in range(a.boot):
        k = rng.integers(0, len(R), len(R))
        bs.append((v[k].sum()) / n[k].sum())
    return v.sum() / n.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


for lbl, v in (("GLOBAL best (chosen outside the scene group)", G), ("SCENE best (chosen on other runs of the same scene)", S),
               ("SCENE minus GLOBAL  <- realisable headroom", S - G), ("SEQ-ORACLE minus GLOBAL (optimistic, reference only)", O - G)):
    m, lo, hi = bsum(v)
    print(f"  {lbl:58s} {m:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
#print(f"  share of sequences where SCENE choice beats GLOBAL: {np.mean(S > G):.2f}  (n={len(R)})")
#print("\nchosen choice index (combo*4+mask_idx; mask_idx 0..3 = masks 2,3,6,7) per sequence: global / scene")
for r in R:
    print(f"  {r[0]:28s} group {r[1]:>3s}  n={r[2]:4d}  global {r[6]:3d}  scene {r[7]:3d}")
