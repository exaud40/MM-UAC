# -*- coding: utf-8 -*-
"""
Created on Sat Dec 26 13:26:27 2026

@author: Exaud
"""

import numpy as np
from data import cache as C
import argparse, csv, json, shutil, time
from multiprocessing import Pool
from pathlib import Path


def voxel_downsample(pts, size):
    if len(pts) == 0:
        return pts
    ijk = np.floor(pts[:, :3] / size).astype(np.int64)
    ijk -= ijk.min(axis=0)
    dims = ijk.max(axis=0) + 1
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    out = np.empty((len(cnt), 4), np.float32)
    for j in range(4):
        out[:, j] = np.bincount(inv, weights=pts[:, j], minlength=len(cnt)) / cnt
    return out


def one(task):
    rec, old_path, new_path, voxels = task
    new_path = Path(new_path)
    if new_path.exists():
        return rec["seq"], rec["key"], None
    pts = C.roi_points(C.parse_pcd_ascii(rec["uris"]["lidar"]))
    iscale = float(np.percentile(pts[:, 3], 99)) if len(pts) else 1.0
    levels = [pts] + [voxel_downsample(pts, v) for v in voxels]
    lidar = np.stack([C.rasterize_lidar(p, iscale) for p in levels])
    lb = [C.lidar_payload_bytes(p) for p in levels]
    npts = [len(p) for p in levels]
    z = np.load(old_path)
    pay = z["payload"].copy(); pay[0] = lb
    np.savez_compressed(new_path, lidar=lidar, cam=z["cam"], cam_valid=z["cam_valid"], radar=z["radar"], payload=pay,
                        n_points=np.array(npts), radar_duplicate=z["radar_duplicate"])
    occ = [float((l[0] > 0).mean()) for l in lidar]
    return rec["seq"], rec["key"], (lb, npts, occ)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True); ap.add_argument("--old", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--voxels", default="0.5,1.0"); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    voxels = [float(v) for v in a.voxels.split(",")]
    assert len(voxels) == 2
    old, out = Path(a.old), Path(a.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    shutil.copy(old / "gt.json", out / "gt.json")
    rows = list(csv.DictReader(open(old / "meta.csv", newline="")))
    if not rows:
        raise SystemExit(f"{old / 'meta.csv'} has no frames; rerun data-index and data-cache first")
    idx = json.load(open(a.index, encoding="utf-8"))
    recs = {(f["seq"], str(f["key"])): f for f in idx["frames"]}
    tasks = []
    for r in rows:
        rec = recs[(r["seq"], r["key"])]
        nm = f"{r['seq']}__{r['key']}.npz"
        tasks.append((rec, old / "frames" / nm, out / "frames" / nm, voxels))
    stats, t0 = {}, time.time()
    with Pool(a.workers) as pool:
        for i, (s, k, st) in enumerate(pool.imap_unordered(one, tasks, chunksize=1)):
            if st is not None:
                stats[(s, str(k))] = st
            if i % 50 == 0 or i == len(tasks) - 1:
                print(f"[{i + 1}/{len(tasks)}] {time.time() - t0:.0f}s", flush=True)
    for r in rows:   # new meta from the written files (also covers frames skipped because they already existed)
        z = np.load(out / "frames" / f"{r['seq']}__{r['key']}.npz")
        for l in range(3):
            r[f"bytes_lidar_L{l}"] = int(z["payload"][0][l]); r[f"n_points_L{l}"] = int(z["n_points"][l])
    with open(out / "meta.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    b = np.array([[int(r[f"bytes_lidar_L{l}"]) for l in range(3)] for r in rows], float)
    print("\nmean LiDAR payload bytes per level:", b.mean(0).round(0), "| relative to L0:", (b.mean(0) / b.mean(0)[0]).round(3))
    if stats:
        occ = np.array([v[2] for v in stats.values()])
        print("mean occupied-cell fraction per level:", occ.mean(0).round(5), "| relative to L0:", (occ.mean(0) / occ.mean(0)[0]).round(3))
    print("wrote", out)


if __name__ == "__main__":
    main()
