# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 20:35:26 2026

@author: Exaud
"""

from __future__ import annotations

import numpy as np

from data import cache as C

STRIDE = 2
HH, WW, CELL = C.NX // STRIDE, C.NY // STRIDE, C.RES * STRIDE
N_CLS = len(C.CLASSES)
N_IN = 8
CLASS_THR = np.array([1.0, 1.0, 2.0, 1.0, 2.0, 8.0, 2.0])
SIGMA = np.array([1.0, 1.0, 1.5, 1.0, 3.0, 12.0, 3.0])          # Gaussian sigma in 0.5 m cells
SCORE_THR = 0.3


def load_frame(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def build_input(z, levels, mask):
    """levels = (camera, lidar, radar) in {0,1,2} 
    mask bits camera=1, lidar=2, radar=4."""
    x = np.zeros((N_IN, C.NX, C.NY), np.float32)
    if mask & 2:
        x[0:3] = z["lidar"][levels[1]] / 255.0
    if mask & 1:
        x[3:6] = z["cam"][levels[0]] / 255.0
        x[6] = z["cam_valid"] / 255.0
    if mask & 4:
        x[7] = z["radar"][levels[2]] / 255.0
    return x


def make_targets(gt):
    """gt: list of [cls, x, y, z, sx, sy, sz, yaw] -> heat (7,HH,WW), 
    offset (2,HH,WW), centre mask (HH,WW)."""
    heat = np.zeros((N_CLS, HH, WW), np.float32)
    off = np.zeros((2, HH, WW), np.float32)
    cm = np.zeros((HH, WW), np.float32)
    ii, jj = np.arange(HH)[:, None], np.arange(WW)[None, :]
    for g in gt:
        c, x, y = int(g[0]), g[1], g[2]
        fx, fy = (x - C.X_MIN) / CELL, (y - C.Y_MIN) / CELL
        i, j = int(fx), int(fy)
        if not (0 <= i < HH and 0 <= j < WW):
            continue
        heat[c] = np.maximum(heat[c], np.exp(-((ii - i) ** 2 + (jj - j) ** 2) / (2.0 * SIGMA[c] ** 2)))
        heat[c, i, j] = 1.0
        off[:, i, j] = (fx - i, fy - j)
        cm[i, j] = 1.0
    return heat, off, cm


def gt_array(gt):
    """-> (M,3) [cls, x, y]."""
    return np.array([[g[0], g[1], g[2]] for g in gt], float).reshape(-1, 3)

# metrics
def match_frame(dets, gts):
    """dets (N,4) [cls,score,x,y], gts (M,3) [cls,x,y]; greedy by score within a class -> (tp flags, n_gt per class)."""
    tp = np.zeros(len(dets), bool)
    ngt = np.bincount(gts[:, 0].astype(int), minlength=N_CLS) if len(gts) else np.zeros(N_CLS, int)
    for c in range(N_CLS):
        di = np.where(dets[:, 0] == c)[0] if len(dets) else np.array([], int)
        gi = np.where(gts[:, 0] == c)[0] if len(gts) else np.array([], int)
        if len(di) == 0 or len(gi) == 0:
            continue
        used = np.zeros(len(gi), bool)
        for d in di[np.argsort(-dets[di, 1])]:
            dist = np.hypot(gts[gi, 1] - dets[d, 2], gts[gi, 2] - dets[d, 3])
            dist[used] = np.inf
            k = int(np.argmin(dist))
            if dist[k] <= CLASS_THR[c]:
                tp[d], used[k] = True, True
    return tp, ngt


def frame_f1(dets, gts, thr=SCORE_THR):
    d = dets[dets[:, 1] >= thr] if len(dets) else dets
    tp, ngt = match_frame(d, gts)
    TP = int(tp.sum())
    FP, FN = len(d) - TP, int(ngt.sum()) - TP
    return 1.0 if TP + FP + FN == 0 else 2.0 * TP / (2.0 * TP + FP + FN)


def frame_conf(dets, thr=SCORE_THR):
    d = dets[dets[:, 1] >= thr] if len(dets) else dets
    return float(d[:, 1].mean()) if len(d) else 0.0


def average_precision(scores, tp, n_gt):
    if n_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    o = np.argsort(-np.asarray(scores))
    tp = np.asarray(tp, bool)[o]
    tpc, fpc = np.cumsum(tp), np.cumsum(~tp)
    rec, prec = tpc / n_gt, tpc / np.maximum(tpc + fpc, 1)
    mrec, mpre = np.concatenate([[0.0], rec, [1.0]]), np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def dataset_map(frames):
    """create frames
    iterable of (dets (N,4), gts (M,3))
    -> (mAP over classes with ground truth,
        per-class AP, n_gt per class)."""
    sc = [[] for _ in range(N_CLS)]
    tpl = [[] for _ in range(N_CLS)]
    ng = np.zeros(N_CLS, int)
    for dets, gts in frames:
        tp, n = match_frame(dets, gts)
        ng += n
        for c in range(N_CLS):
            m = dets[:, 0] == c if len(dets) else np.array([], bool)
            sc[c] += list(dets[m, 1])
            tpl[c] += list(tp[m])
    aps = np.array([average_precision(sc[c], tpl[c], ng[c]) for c in range(N_CLS)])
    return (float(np.nanmean(aps)) if (ng > 0).any() else float("nan")), aps, ng
