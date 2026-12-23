# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 21:41:18 2026

@author: Exaud
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

X_MIN, X_MAX, Y_MIN, Y_MAX, RES = -10.0, 150.0, -25.0, 25.0, 0.25
Z_MIN, Z_MAX = -2.0, 10.0
NX, NY = int(round((X_MAX - X_MIN) / RES)), int(round((Y_MAX - Y_MIN) / RES))
CLASSES = ["person", "signal", "catenary_pole", "signal_pole", "road_vehicle", "train", "buffer_stop"]
LIDAR_KEEP = (1.0, 0.5, 0.25)
CAM_SCALE, CAM_Q = (0.5, 0.25, 0.125), (90, 80, 70)
RADAR_SCALE = (1.0, 0.5, 0.25)
RADAR_A = np.array([[0.0612, -2.8562, 1428.94], [-2.8561, -0.0608, 1427.97]])
CAM_AXES = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)
XS = X_MIN + (np.arange(NX) + 0.5) * RES
YS = Y_MIN + (np.arange(NY) + 0.5) * RES
GX, GY = np.meshgrid(XS, YS, indexing="ij")                    # (NX, NY)


# LiDAR
def parse_pcd_ascii(path):
    import pandas as pd
    n_header = 0
    with open(path, "rb") as f:
        for line in f:
            n_header += 1
            if line.startswith(b"DATA"):
                break
    df = pd.read_csv(path, sep=r"\s+", header=None, skiprows=n_header, usecols=[0, 1, 2, 3],
                     dtype=np.float32, engine="c")
    a = df.to_numpy()
    return a[np.isfinite(a).all(axis=1)]


def roi_points(pts):
    m = ((pts[:, 0] >= X_MIN) & (pts[:, 0] < X_MAX) & (pts[:, 1] >= Y_MIN) & (pts[:, 1] < Y_MAX)
         & (pts[:, 2] >= Z_MIN) & (pts[:, 2] < Z_MAX))
    return pts[m]


def rasterize_lidar(pts, iscale):
    """pts (N,4) x y z intensity inside the ROI -> (3, NX, NY) uint8."""
    out = np.zeros((3, NX, NY), np.uint8)
    if len(pts) == 0:
        return out
    ix = np.clip(((pts[:, 0] - X_MIN) / RES).astype(np.int64), 0, NX - 1)
    iy = np.clip(((pts[:, 1] - Y_MIN) / RES).astype(np.int64), 0, NY - 1)
    flat = ix * NY + iy
    cnt = np.bincount(flat, minlength=NX * NY).astype(np.float32)
    zmax = np.full(NX * NY, -np.inf, np.float32)
    np.maximum.at(zmax, flat, pts[:, 2])
    isum = np.bincount(flat, weights=pts[:, 3], minlength=NX * NY)
    occ = cnt > 0
    c0 = np.clip(np.log1p(cnt) / math.log1p(30.0), 0, 1)
    c1 = np.where(occ, np.clip((zmax - Z_MIN) / (Z_MAX - Z_MIN), 0, 1), 0)
    c2 = np.where(occ, np.clip(isum / np.maximum(cnt, 1) / max(iscale, 1e-6), 0, 1), 0)
    for k, c in enumerate((c0, c1, c2)):
        out[k] = np.round(255 * c).astype(np.uint8).reshape(NX, NY)
    return out


def lidar_payload_bytes(pts):
    if len(pts) == 0:
        return 0
    q = [np.clip(np.round(pts[:, j] * 100.0), -32768, 32767).astype("<i2").tobytes() for j in range(3)]
    inten = np.clip(np.round(pts[:, 3]), 0, 255).astype(np.uint8).tobytes()
    return len(zlib.compress(b"".join(q) + inten, 3))


# camera
class CameraModel:
    def __init__(self, K, dist, t, R, use_dist=False):
        self.K, self.dist, self.t, self.R, self.use_dist = np.asarray(K, float), np.asarray(dist, float), \
            np.asarray(t, float), np.asarray(R, float), use_dist

    @staticmethod
    def quat_to_R(q):
        x, y, z, w = q
        n = math.sqrt(x * x + y * y + z * z + w * w)
        x, y, z, w = x / n, y / n, z / n, w / n
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

    @classmethod
    def from_openlabel(cls, ol, name="rgb_center", use_dist=False):
        sp = ol["streams"][name]["stream_properties"]["intrinsics_pinhole"]
        K = np.array(sp["camera_matrix"]).reshape(3, 4)[:, :3]
        pose = ol["coordinate_systems"][name]["pose_wrt_parent"]
        return cls(K, sp.get("distortion_coeffs", [0] * 5), pose["translation"], cls.quat_to_R(pose["quaternion"]),
                   use_dist)

    def project(self, P):
        """P (N,3) points in the base frame -> (u, v, depth)."""
        pc = (CAM_AXES @ (self.R.T @ (np.asarray(P, float) - self.t).T)).T
        z = pc[:, 2]
        xn, yn = pc[:, 0] / np.maximum(z, 1e-6), pc[:, 1] / np.maximum(z, 1e-6)
        if self.use_dist:
            k1, k2, p1, p2, k3 = (list(self.dist) + [0] * 5)[:5]
            r2 = xn * xn + yn * yn
            rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
            xd = xn * rad + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn)
            yd = yn * rad + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn
            xn, yn = xd, yd
        return self.K[0, 0] * xn + self.K[0, 2], self.K[1, 1] * yn + self.K[1, 2], z

    def ipm(self, width, height):
        """Pixel coordinates of every BEV cell on the plane z = 0; valid = visible in front of the camera."""
        P = np.stack([GX.ravel(), GY.ravel(), np.zeros(GX.size)], axis=1)
        u, v, z = self.project(P)
        valid = (z > 0.5) & (u >= 0) & (u <= width - 1) & (v >= 0) & (v <= height - 1)
        return u.reshape(NX, NY), v.reshape(NX, NY), valid.reshape(NX, NY)


def jpeg_roundtrip(img, scale, quality):
    w, h = img.size
    small = img.resize((max(int(round(w * scale)), 1), max(int(round(h * scale)), 1)), Image.BOX)
    buf = io.BytesIO()
    small.save(buf, format="JPEG", quality=quality)
    nbytes = buf.tell()
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB")), nbytes


def camera_bev(img_arr, scale, u, v, valid):
    """img_arr (h, w, 3) decoded at `scale`; (u, v) full-resolution pixel coords per cell."""
    us, vs = (u + 0.5) * scale - 0.5, (v + 0.5) * scale - 0.5
    out = np.zeros((3, NX, NY), np.uint8)
    for c in range(3):
        s = map_coordinates(img_arr[:, :, c].astype(np.float32), [vs, us], order=1, mode="nearest")
        out[c] = np.where(valid, np.clip(np.round(s), 0, 255), 0).astype(np.uint8)
    return out


# radar
def radar_geometry(width=2856, height=1428):
    u = RADAR_A[0, 0] * GX + RADAR_A[0, 1] * GY + RADAR_A[0, 2]
    v = RADAR_A[1, 0] * GX + RADAR_A[1, 1] * GY + RADAR_A[1, 2]
    valid = (u >= 0) & (u <= width - 1) & (v >= 0) & (v <= height - 1)
    box = (int(np.floor(u[valid].min())) - 2, int(np.floor(v[valid].min())) - 2,
           int(np.ceil(u[valid].max())) + 3, int(np.ceil(v[valid].max())) + 3)
    return u, v, valid, (max(box[0], 0), max(box[1], 0), min(box[2], width), min(box[3], height))


def radar_levels(img, u, v, valid, box):
    crop = img.crop(box)
    out, sizes = np.zeros((3, NX, NY), np.uint8), []
    for lv, s in enumerate(RADAR_SCALE):
        w, h = crop.size
        small = crop.resize((max(int(round(w * s)), 1), max(int(round(h * s)), 1)), Image.BOX) if s != 1.0 else crop
        buf = io.BytesIO()
        small.save(buf, format="PNG")
        sizes.append(buf.tell())
        arr = np.asarray(small, np.float32)
        us, vs = (u - box[0] + 0.5) * s - 0.5, (v - box[1] + 0.5) * s - 0.5
        samp = map_coordinates(arr, [vs, us], order=1, mode="nearest")
        out[lv] = np.where(valid, np.clip(np.round(samp), 0, 255), 0).astype(np.uint8)
    return out, sizes


# for one frame
_IPM_CACHE = {}


def build_frame(task):
    rec, cam_cfg, out_path = task
    out_path = Path(out_path)
    if out_path.exists():
        return rec["seq"], rec["key"], "skipped"
    uris = rec["uris"]
    t0 = time.time()
    pts = roi_points(parse_pcd_ascii(uris["lidar"]))
    iscale = float(np.percentile(pts[:, 3], 99)) if len(pts) else 1.0
    perm = np.random.default_rng(rec["key"]).permutation(len(pts))
    lidar, lid_bytes, npts = [], [], []
    for keep in LIDAR_KEEP:
        sub = pts[perm[: int(round(keep * len(pts)))]]
        lidar.append(rasterize_lidar(sub, iscale))
        lid_bytes.append(lidar_payload_bytes(sub))
        npts.append(len(sub))
    # camera
    img = Image.open(uris["rgb_center"]).convert("RGB")
    key = json.dumps(cam_cfg, sort_keys=True)
    if key not in _IPM_CACHE:
        cm = CameraModel(cam_cfg["K"], cam_cfg["dist"], cam_cfg["t"], np.array(cam_cfg["R"]), cam_cfg["use_dist"])
        _IPM_CACHE[key] = cm.ipm(img.size[0], img.size[1])
    u, v, valid = _IPM_CACHE[key]
    cam, cam_bytes = [], []
    for s, q in zip(CAM_SCALE, CAM_Q):
        arr, nb = jpeg_roundtrip(img, s, q)
        cam.append(camera_bev(arr, s, u, v, valid))
        cam_bytes.append(nb)
    # radar
    ru, rv, rvalid, box = radar_geometry()
    radar, rad_bytes = radar_levels(Image.open(uris["radar"]).convert("L"), ru, rv, rvalid, box)
    np.savez_compressed(out_path, lidar=np.stack(lidar), cam=np.stack(cam), cam_valid=(valid * 255).astype(np.uint8),
                        radar=radar, payload=np.array([lid_bytes, cam_bytes, rad_bytes], np.int64),
                        n_points=np.array(npts), radar_duplicate=np.array(bool(rec.get("radar_duplicate", False))))
    return rec["seq"], rec["key"], f"{time.time() - t0:.1f}s"


#labels, folds, camera choice
def class_gt(ol, key):
    types = {oid: o.get("type", "unknown") for oid, o in ol.get("objects", {}).items()}
    out = []
    for oid, o in ol["frames"][str(key)].get("objects", {}).items():
        for c in o.get("object_data", {}).get("cuboid", []):
            if c.get("coordinate_system") != "lidar" or types.get(oid) not in CLASSES:
                continue
            x, y, z, qx, qy, qz, qw, sx, sy, sz = c["val"]
            if not (X_MIN <= x < X_MAX and Y_MIN <= y < Y_MAX):
                continue
            yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
            out.append([CLASSES.index(types[oid]), x, y, z, sx, sy, sz, yaw])
    return out


def hit_rate(ol, cam):
    P, B = [], []
    for fr in list(ol["frames"].values())[::3]:
        for o in fr.get("objects", {}).values():
            od = o.get("object_data", {})
            cub = [c for c in od.get("cuboid", []) if c.get("coordinate_system") == "lidar"]
            box = [b for b in od.get("bbox", []) if b.get("coordinate_system") == "rgb_center"]
            if cub and box:
                P.append(cub[0]["val"][:3])
                B.append(box[0]["val"])
    if len(P) < 5:
        return 0.0
    P, B = np.array(P), np.array(B)
    u, v, z = cam.project(P)
    return float(np.mean((z > 0.5) & (np.abs(u - B[:, 0]) < 0.75 * B[:, 2]) & (np.abs(v - B[:, 1]) < 0.75 * B[:, 3])))


def assign_folds(groups_to_frames, n_folds=5):
    folds = [[] for _ in range(n_folds)]
    load = [0] * n_folds
    for g, n in sorted(groups_to_frames.items(), key=lambda kv: -kv[1]):
        k = int(np.argmin(load))
        folds[k].append(g)
        load[k] += n
    return {g: k for k, gs in enumerate(folds) for g in gs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", default="cache")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="only the first N frames (try-out)")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    idx = json.load(open(a.index, encoding="utf-8"))
    frames = idx["frames"]
    if a.limit:
        step = max(len(frames) // a.limit, 1)
        frames = frames[::step][: a.limit]
    seq_dir = {s: i["dir"] for s, i in idx["sequences"].items()}
    cams, gt = {}, {}
    for s in sorted({f["seq"] for f in frames}):
        lp = os.path.join(seq_dir[s], f"{s}_labels.json")
        with open(lp, encoding="utf-8", errors="replace") as fh:
            ol = json.load(fh)["openlabel"]
        c0, c1 = CameraModel.from_openlabel(ol, use_dist=False), CameraModel.from_openlabel(ol, use_dist=True)
        h0, h1 = hit_rate(ol, c0), hit_rate(ol, c1)
        use = h1 > h0 + 0.01
        cm = c1 if use else c0
        cams[s] = dict(K=cm.K.tolist(), dist=cm.dist.tolist(), t=cm.t.tolist(), R=cm.R.tolist(), use_dist=bool(use))
        print(f"{s}: camera hit rate without / with distortion {h0:.2f} / {h1:.2f} -> distortion {'on' if use else 'off'}")
        for f in frames:
            if f["seq"] == s:
                gt[f"{s}__{f['key']}"] = class_gt(ol, f["key"])
    json.dump(gt, open(out / "gt.json", "w"))
    tasks = [(f, cams[f["seq"]], out / "frames" / f"{f['seq']}__{f['key']}.npz") for f in frames]
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, (s, k, msg) in enumerate(pool.imap_unordered(build_frame, tasks, chunksize=1)):
            if i % 20 == 0 or i == len(tasks) - 1:
                print(f"[{i + 1}/{len(tasks)}] {s} {k} {msg}  elapsed {time.time() - t0:.0f}s", flush=True)
    # meta table
    g2n = {}
    for f in frames:
        g2n[f["group"]] = g2n.get(f["group"], 0) + 1
    fold = assign_folds(g2n)
    import csv
    with open(out / "meta.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seq", "key", "group", "fold", "radar_duplicate", "n_gt"] +
                   [f"bytes_{m}_L{l}" for m in ("lidar", "camera", "radar") for l in range(3)] +
                   [f"n_points_L{l}" for l in range(3)])
        for f in frames:
            z = np.load(out / "frames" / f"{f['seq']}__{f['key']}.npz")
            w.writerow([f["seq"], f["key"], f["group"], fold[f["group"]], int(f.get("radar_duplicate", False)),
                        len(gt[f"{f['seq']}__{f['key']}"])] + z["payload"].ravel().tolist() + z["n_points"].tolist())
    print("wrote", out / "meta.csv")


if __name__ == "__main__":
    main()
