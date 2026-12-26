# -*- coding: utf-8 -*-
"""
Created on Sat Dec 26 13:30:33 2026

@author: Exaud
"""

from __future__ import annotations
import argparse
import csv
import itertools
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from data import cache as C
from data import metrics as D



#model
def conv_gn(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.GroupNorm(8, cout), nn.ReLU(inplace=True))


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.a, self.b = conv_gn(cin, cout, stride), conv_gn(cout, cout)

    def forward(self, x):
        return self.b(self.a(x))


class BevNet(nn.Module):
    def __init__(self, cin=D.N_IN, n_cls=D.N_CLS, w=32):
        super().__init__()
        self.stem = conv_gn(cin, w)                      # 640 x 200
        self.s1 = Block(w, 2 * w, 2)                     # 320 x 100
        self.s2 = Block(2 * w, 4 * w, 2)                 # 160 x 50
        self.s3 = Block(4 * w, 8 * w, 2)                 # 80 x 25
        self.s4 = Block(8 * w, 8 * w, 2)                 # 40 x 13
        self.d3 = conv_gn(16 * w, 4 * w)
        self.d2 = conv_gn(8 * w, 2 * w)
        self.d1 = conv_gn(4 * w, 2 * w)
        self.drop = nn.Dropout2d(0.1)
        self.heat = nn.Sequential(nn.Conv2d(2 * w, 2 * w, 3, 1, 1), nn.ReLU(inplace=True), nn.Conv2d(2 * w, n_cls, 1))
        self.off = nn.Sequential(nn.Conv2d(2 * w, 2 * w, 3, 1, 1), nn.ReLU(inplace=True), nn.Conv2d(2 * w, 2, 1))
        self.heat[-1].bias.data.fill_(-2.19)

    @staticmethod
    def up(x, ref):
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x):
        f0 = self.stem(x)
        f1 = self.s1(f0)
        f2 = self.s2(f1)
        f3 = self.s3(f2)
        f4 = self.s4(f3)
        u3 = self.d3(torch.cat([self.up(f4, f3), f3], 1))
        u2 = self.d2(torch.cat([self.up(u3, f2), f2], 1))
        u1 = self.drop(self.d1(torch.cat([self.up(u2, f1), f1], 1)))
        return self.heat(u1), torch.sigmoid(self.off(u1))


def focal_loss(logits, target):
    p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1).float()
    pos_loss = -torch.log(p) * (1 - p) ** 2 * pos
    neg_loss = -torch.log(1 - p) * p ** 2 * (1 - target) ** 4 * (1 - pos)
    return (pos_loss.sum() + neg_loss.sum()) / pos.sum().clamp(min=1.0)


def offset_loss(pred, target, cmask):
    m = cmask.unsqueeze(1)
    return (torch.abs(pred.float() - target) * m).sum() / (m.sum() * 2).clamp(min=1.0)


@torch.no_grad()
def decode(heat_logits, off, k=100, thr=0.05):
    """-> list over the batch of arrays (N,4) [cls, score, x_m, y_m]."""
    heat = torch.sigmoid(heat_logits)
    heat = heat * (F.max_pool2d(heat, 3, 1, 1) == heat).float()
    B, _, H, W = heat.shape
    scores, inds = heat.reshape(B, -1).topk(min(k, heat.numel() // B))
    out = []
    for b in range(B):
        keep = scores[b] >= thr
        sc, ind = scores[b][keep], inds[b][keep]
        if len(sc) == 0:
            out.append(np.zeros((0, 4)))
            continue
        cls, pos = ind // (H * W), ind % (H * W)
        i, j = pos // W, pos % W
        x = (i.float() + off[b, 0, i, j]) * D.CELL + C.X_MIN
        y = (j.float() + off[b, 1, i, j]) * D.CELL + C.Y_MIN
        out.append(np.stack([cls.float().cpu().numpy(), sc.float().cpu().numpy(), x.cpu().numpy(), y.cpu().numpy()], 1))
    return out


#data
class TrainSet(torch.utils.data.Dataset):
    def __init__(self, cache, names, gt):
        self.cache, self.names, self.gt = Path(cache), names, gt

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        rng = np.random.default_rng()                    # fresh entropy per call: workers do not share a seed
        name = self.names[i]
        z = D.load_frame(self.cache / "frames" / f"{name}.npz")
        mask = 7 if rng.random() < 0.4 else int(rng.integers(1, 7))
        levels = tuple(int(v) for v in rng.integers(0, 3, 3))
        x = D.build_input(z, levels, mask)
        gts = [list(g) for g in self.gt[name]]
        if rng.random() < 0.5:                           # mirror left-right (grid is symmetric in y)
            x = x[:, :, ::-1].copy()
            for g in gts:
                g[2] = -g[2]
        keep = (rng.random((C.NX, C.NY)) > rng.uniform(0.0, 0.3)).astype(np.float32)
        x[0:3] *= keep                                   # random LiDAR cell dropout
        heat, off, cm = D.make_targets(gts)
        return torch.from_numpy(x), torch.from_numpy(heat), torch.from_numpy(off), torch.from_numpy(cm)


def read_meta(cache):
    with open(Path(cache) / "meta.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return rows, [f"{r['seq']}__{r['key']}" for r in rows], [int(r["fold"]) for r in rows]


@torch.no_grad()
def predict(model, z, cfgs, device, bs=21, amp=False):
    model.eval()
    out = []
    for s in range(0, len(cfgs), bs):
        x = torch.from_numpy(np.stack([D.build_input(z, lv, mk) for lv, mk in cfgs[s:s + bs]])).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            heat, off = model(x)
        out += decode(heat.float(), off.float())
    return out


def evaluate_map(model, cache, names, gt, device, cfg=((0, 0, 0), 7), amp=False, min_range=-1e9, max_range=1e9):
    frames = []
    for n in names:
        z = D.load_frame(Path(cache) / "frames" / f"{n}.npz")
        d, g = predict(model, z, [cfg], device, amp=amp)[0], D.gt_array(gt[n])
        if len(d):
            d = d[(d[:, 2] >= min_range) & (d[:, 2] < max_range)]
        if len(g):
            g = g[(g[:, 1] >= min_range) & (g[:, 1] < max_range)]
        frames.append((d, g))
    return D.dataset_map(frames)


#train
def train_fold(a, fold, device):
    cache = Path(a.cache)
    rows, names, folds = read_meta(cache)
    gt = json.load(open(cache / "gt.json"))
    vfold = (fold + 1) % 5
    tr = [n for n, f in zip(names, folds) if f not in (fold, vfold)]
    va = [n for n, f in zip(names, folds) if f == fold]            # TEST fold (only logged)
    vl = [n for n, f in zip(names, folds) if f == vfold]           # VALIDATION fold (selects the checkpoint)
    if not tr:
        raise SystemExit(f"no training frames for fold {fold} in {cache}; run data-index, data-cache and data-lidar-ladder first")
    ds = TrainSet(cache, tr, gt)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                                     pin_memory=device.type == "cuda", persistent_workers=a.workers > 0)
    model = BevNet(w=a.width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    total = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=a.amp and device.type == "cuda")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"fold {fold}: {len(tr)} train, {len(vl)} validation (fold {vfold}), {len(va)} test frames, {len(dl)} steps/epoch", flush=True)
    best = -1.0
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        tot, n = 0.0, 0
        for x, heat, off, cm in dl:
            x, heat, off, cm = x.to(device), heat.to(device), off.to(device), cm.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=a.amp and device.type == "cuda"):
                ph, po = model(x)
            loss = focal_loss(ph, heat) + offset_loss(po, off, cm)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot, n = tot + float(loss), n + 1
        msg = f"fold {fold} epoch {ep + 1}/{a.epochs} loss {tot / max(n, 1):.4f} ({time.time() - t0:.0f}s)"
        if (ep + 1) % 2 == 0 or ep + 1 == a.epochs:
            mv = evaluate_map(model, cache, vl, gt, device, amp=a.amp)[0]
            mv = -1.0 if mv != mv else mv
            msg += f"  validation mAP {mv:.3f}"
            if mv > best:
                best = mv
                torch.save({"model": model.state_dict(), "width": a.width, "epoch": ep + 1, "fold": fold, "val_map": mv}, out / f"det_fold{fold}.pt")
                msg += " *saved*"
            if (ep + 1) % 4 == 0:
                mt = evaluate_map(model, cache, va, gt, device, amp=a.amp)[0]
                msg += f"  | test mAP (logged only) {mt:.3f}"
        print(msg, flush=True)
    ck = torch.load(out / f"det_fold{fold}.pt", map_location=device)
    model.load_state_dict(ck["model"])
    print(f"fold {fold}: best validation epoch {ck['epoch']} (val mAP {ck['val_map']:.3f})", flush=True)
    m, aps, ng = evaluate_map(model, cache, va, gt, device, amp=a.amp)
    print(f"fold {fold} final held-out mAP {m:.3f}; per class AP "
          + ", ".join(f"{C.CLASSES[c]}={aps[c]:.2f}(n={ng[c]})" for c in range(D.N_CLS) if ng[c] > 0), flush=True)


#table
def unique_cfgs():
    cfgs = []
    for mask in range(1, 8):
        present = [i for i in range(3) if mask >> i & 1]
        for lv in itertools.product(range(3), repeat=len(present)):
            levels = [0, 0, 0]
            for i, l in zip(present, lv):
                levels[i] = l
            cfgs.append((tuple(levels), mask))
    return cfgs


def rank(v):
    return np.argsort(np.argsort(v)).astype(float)


def make_table(a, device):
    cache = Path(a.cache)
    rows, names, folds = read_meta(cache)
    if not rows:
        raise SystemExit(f"{cache / 'meta.csv'} has no frames; run data-index, data-cache and data-lidar-ladder first")
    gt = json.load(open(cache / "gt.json"))
    cfgs = unique_cfgs()
    Fn = len(names)
    acc, conf = np.zeros((Fn, 27, 8), np.float16), np.zeros((Fn, 27, 8), np.float16)
    ndet = np.zeros((Fn, 27, 8), np.int16)
    uniform = {}
    t0 = time.time()
    for fold in sorted(set(folds)):
        ck = torch.load(Path(a.ckpt) / f"det_fold{fold}.pt", map_location=device)
        model = BevNet(w=ck["width"]).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        idxs = [i for i, f in enumerate(folds) if f == fold]
        for k, i in enumerate(idxs):
            z = D.load_frame(cache / "frames" / f"{names[i]}.npz")
            gts = D.gt_array(gt[names[i]])
            dets = predict(model, z, cfgs, device, bs=a.bs, amp=a.amp)
            res = {}
            for cfg, d in zip(cfgs, dets):
                n_ok = int((d[:, 1] >= D.SCORE_THR).sum()) if len(d) else 0
                res[cfg] = (D.frame_f1(d, gts), D.frame_conf(d), n_ok)
                lv, mk = cfg
                pres = [lv[j] for j in range(3) if mk >> j & 1]
                if len(set(pres)) == 1:
                    uniform.setdefault((mk, pres[0]), []).append((d, gts))
            for c in range(27):
                levels = (c // 9, (c // 3) % 3, c % 3)
                for mask in range(1, 8):
                    canon = tuple(levels[j] if mask >> j & 1 else 0 for j in range(3))
                    acc[i, c, mask], conf[i, c, mask], ndet[i, c, mask] = res[(canon, mask)]
            if k % 25 == 0:
                print(f"fold {fold}: {k + 1}/{len(idxs)} frames ({time.time() - t0:.0f}s)", flush=True)
    pay = np.array([[[int(r[f"bytes_{m}_L{l}"]) for l in range(3)] for m in ("camera", "lidar", "radar")] for r in rows], np.int64)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "accuracy_table.npz", acc=acc, conf=conf, n_det=ndet, payload_bytes=pay,
                        names=np.array(names), folds=np.array(folds))
    with open(out / "table_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mask(cam=1,lidar=2,radar=4)", "level", "mAP"] + [f"AP_{c}" for c in C.CLASSES])
        for (mk, lv), fr in sorted(uniform.items()):
            m, aps, ng = D.dataset_map(fr)
            w.writerow([mk, lv, f"{m:.4f}"] + [("" if ng[c] == 0 else f"{aps[c]:.4f}") for c in range(D.N_CLS)])
    a_all, c_all = acc[:, :, 1:].astype(float).ravel(), conf[:, :, 1:].astype(float).ravel()
    lines = ["confidence-vs-accuracy proxy check (frames x combos x masks 1..7):",
             f"  Pearson {np.corrcoef(a_all, c_all)[0, 1]:.3f}   Spearman {np.corrcoef(rank(a_all), rank(c_all))[0, 1]:.3f}"]
    for name, sel in (("LiDAR received", [m for m in range(1, 8) if m & 2]), ("LiDAR NOT received", [m for m in range(1, 8) if not m & 2])):
        x, y = acc[:, :, sel].astype(float).ravel(), conf[:, :, sel].astype(float).ravel()
        if x.std() > 0 and y.std() > 0:
            lines.append(f"  {name}: Pearson {np.corrcoef(x, y)[0, 1]:.3f}   mean acc {x.mean():.3f}   mean conf {y.mean():.3f}")
    print("\n".join(lines))
    (out / "proxy_check.txt").write_text("\n".join(lines))
    print("wrote", out)


#self-test
def selftest(a, device):
    torch.manual_seed(0)
    model = BevNet(w=a.width).to(device)
    ix, iy = int((40.3 - C.X_MIN) / C.RES), int((2.2 - C.Y_MIN) / C.RES)
    x = torch.rand(2, D.N_IN, C.NX, C.NY) * 0.05
    x[0, 0, ix - 1:ix + 2, iy - 1:iy + 2] = 1.0
    x = x.to(device)
    heat, off, cm = D.make_targets([[0, 40.3, 2.2, 1, .8, .8, 1.9, 0.0]])
    heat2, off2, cm2 = D.make_targets([])
    th = torch.from_numpy(np.stack([heat, heat2])).to(device)
    to = torch.from_numpy(np.stack([off, off2])).to(device)
    tc = torch.from_numpy(np.stack([cm, cm2])).to(device)
    ph, po = model(x)
    assert ph.shape == (2, D.N_CLS, D.HH, D.WW) and po.shape == (2, 2, D.HH, D.WW), (ph.shape, po.shape)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    first, t0 = None, time.time()
    for step in range(a.steps):
        ph, po = model(x)
        loss = focal_loss(ph, th) + offset_loss(po, to, tc)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = float(loss) if first is None else first
    print(f"loss {first:.3f} -> {float(loss):.3f} in {a.steps} steps ({(time.time() - t0) / a.steps:.2f} s/step on {device})")
    assert all(p.grad is not None for p in model.parameters()), "a parameter received no gradient"
    assert float(loss) < 0.3 * first, "loss did not drop enough"
    model.eval()
    with torch.no_grad():
        ph, po = model(x)
    d = decode(ph, po)[0]
    assert len(d) and int(d[0, 0]) == 0 and abs(d[0, 2] - 40.3) < 1.0 and abs(d[0, 3] - 2.2) < 1.0, d[:3]
    assert len(decode(ph, po)[1]) == 0 or decode(ph, po)[1][0, 1] < 0.5
    print(f"top detection: class {int(d[0, 0])}, score {d[0, 1]:.2f}, x {d[0, 2]:.2f}, y {d[0, 3]:.2f} (truth 40.30, 2.20)")
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "train", "table"])
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--fold", default="0")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--amp", action="store_true", help="fp16 autocast (GPU)")
    ap.add_argument("--out", default="det")
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--ckpt", default="det")
    ap.add_argument("--bs", type=int, default=21, help="inference batch (63 configs per frame)")
    ap.add_argument("--steps", type=int, default=100, help="selftest steps")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.cmd == "selftest":
        selftest(a, device)
    elif a.cmd == "train":
        for f in [int(v) for v in a.fold.split(",")]:
            train_fold(a, f, device)
    else:
        make_table(a, device)


if __name__ == "__main__":
    main()
