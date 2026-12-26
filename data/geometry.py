# -*- coding: utf-8 -*-
"""
Created on Sat Dec 26 13:29:27 2026

@author: Exaud
"""

import argparse
import glob
import itertools
import json
import os
from collections import defaultdict

import numpy as np

REPORT = []
MAX_PAIRS = 6000


def say(s=""):
    print(s)
    REPORT.append(str(s))


def quat_to_R(q):
    x, y, z, w = q
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def collect_pairs(ol, pairs, classes, rng, per_seq_cap=400):
    types = {oid: o.get("type", "unknown") for oid, o in ol.get("objects", {}).items()}
    local = []
    for fr in ol.get("frames", {}).values():
        for oid, o in fr.get("objects", {}).items():
            od = o.get("object_data", {})
            cub = [c for c in od.get("cuboid", []) if c.get("coordinate_system") == "lidar"]
            if not cub:
                continue
            v = cub[0]["val"]
            typ = types.get(oid, "unknown")
            classes[typ].append(v)
            for b in od.get("bbox", []):
                local.append((b["coordinate_system"], np.array(v[:3]), np.array(b["val"], float)))
    if len(local) > per_seq_cap:                                  # spread over all sequences
        local = [local[i] for i in rng.choice(len(local), per_seq_cap, replace=False)]
    for s, p, b in local:
        pairs[s].append((p, b))


def signed_perms():
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            M = np.zeros((3, 3))
            for i, (j, s) in enumerate(zip(perm, signs)):
                M[i, j] = s
            if np.linalg.det(M) > 0:
                out.append(M)
    return out


def camera_test(ol, sensor, pr):
    cs = ol["coordinate_systems"][sensor]["pose_wrt_parent"]
    t, R = np.array(cs["translation"]), quat_to_R(cs["quaternion"])
    K = np.array(ol["streams"][sensor]["stream_properties"]["intrinsics_pinhole"]["camera_matrix"]).reshape(3, 4)[:, :3]
    P = np.array([p for p, _ in pr])
    B = np.array([b for _, b in pr])
    res = []
    for flag, name in ((0, "R^T (p-t)"), (1, "R (p-t)")):
        Rm = R.T if flag == 0 else R
        ps = (Rm @ (P - t).T).T
        for M in signed_perms():
            pc = (M @ ps.T).T
            ok = pc[:, 2] > 0.5
            uv = (K @ pc.T).T
            uv = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-6)
            hit = ok & (np.abs(uv[:, 0] - B[:, 0]) < 0.75 * B[:, 2]) & (np.abs(uv[:, 1] - B[:, 1]) < 0.75 * B[:, 3])
            res.append((float(hit.mean()), name, M.astype(int).tolist()))
    res.sort(key=lambda r: -r[0])
    return res[:3]


def radar_fit(pr):
    P = np.array([p for p, _ in pr])
    B = np.array([b for _, b in pr])
    A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
    keep = np.ones(len(P), bool)
    for _ in range(4):
        cu, *_ = np.linalg.lstsq(A[keep], B[keep, 0], rcond=None)
        cv, *_ = np.linalg.lstsq(A[keep], B[keep, 1], rcond=None)
        r = np.hypot(A @ cu - B[:, 0], A @ cv - B[:, 1])
        thr = max(3.0 * np.median(r[keep]) * 1.4826, 3.0)
        keep = r < thr
    return cu, cv, float(np.median(r[keep])), float(keep.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="directory that contains the extracted OSDaR23 sequences")
    ap.add_argument("--out", default="geometry_report.txt")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    files = sorted(glob.glob(os.path.join(a.root, "**", "*_labels.json"), recursive=True))
    if not files:
        raise SystemExit(f"no *_labels.json found under {a.root}\n--root must be the folder where the OSDaR23 archives are extracted (it contains the sequence folders, each with its *_labels.json)")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pairs, classes = defaultdict(list), defaultdict(list)
    first_ol = None
    for i, lp in enumerate(files):
        with open(lp, encoding="utf-8", errors="replace") as f:
            ol = json.load(f)["openlabel"]
        if first_ol is None:
            first_ol = ol
        collect_pairs(ol, pairs, classes, rng)
        print(f"read {i + 1}/{len(files)} {os.path.basename(lp)}", flush=True)
    say(f"label files: {len(files)}")
    say("pairs (object with a LiDAR cuboid AND a 2-D box) per sensor: " + str({k: len(v) for k, v in pairs.items()}))

    say("\n=== radar: affine map  [u v] = [a b c; d e f] [x y 1]  (x = driving direction, y = left, metres) ===")
    if len(pairs.get("radar", [])) > 20:
        cu, cv, med, kept = radar_fit(pairs["radar"][:MAX_PAIRS])
        say(f"u = {cu[0]:.4f} x + {cu[1]:.4f} y + {cu[2]:.2f}")
        say(f"v = {cv[0]:.4f} x + {cv[1]:.4f} y + {cv[2]:.2f}")
        say(f"median residual {med:.1f} px, inliers {100 * kept:.0f} %  ")
    else:
        say("not enough radar pairs")

    say("\n=== cameras: best axis convention  ===")
    for s in sorted(k for k in pairs if k != "radar"):
        if len(pairs[s]) < 20 or s not in first_ol["streams"]:
            continue
        try:
            top = camera_test(first_ol, s, pairs[s][:MAX_PAIRS // 2])
        except Exception as e:
            say(f"{s}: failed {e}")
            continue
        say(f"{s}: n={len(pairs[s])}")
        for h, name, M in top:
            say(f"   hit {100 * h:5.1f} %  {name}  axis matrix {M}")

    say("\n=== LiDAR cuboid statistics per class: centre percentiles and median size ===")
    for typ in sorted(classes, key=lambda t: -len(classes[t])):
        v = np.array(classes[typ])
        pc = lambda j: "/".join(f"{np.percentile(v[:, j], q):.1f}" for q in (1, 50, 99))
        say(f"  {typ:14s} n={len(v):6d}  x {pc(0)}  y {pc(1)}  z {pc(2)}  size {np.median(v[:, 7]):.2f} {np.median(v[:, 8]):.2f} {np.median(v[:, 9]):.2f}")
    allc = np.concatenate([np.array(v) for v in classes.values()])
    for lo, hi in ((0, 100), (-10, 120), (-20, 150)):
        say(f"  share of cuboids with x in [{lo},{hi}]: {100 * np.mean((allc[:, 0] >= lo) & (allc[:, 0] <= hi)):.1f} %")
    for w in (15, 25, 40):
        say(f"  share of cuboids with |y| <= {w}: {100 * np.mean(np.abs(allc[:, 1]) <= w):.1f} %")

    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(REPORT))
    print(f"\nwritten {a.out} ")


if __name__ == "__main__":
    main()
