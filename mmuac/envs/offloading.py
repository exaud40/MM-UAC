# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 21:55:34 2026

@author: Exaud
"""


import csv
import math
import numpy as np
from config import SKIP, Config
from mmuac.bandwidth import solve_equal, solve_optimal
from __future__ import annotations
from mmuac.envs.rail import RailEnv

MOD = ("camera", "lidar", "radar")


class RealData:
    def __init__(self, acc, conf, bits, n_gt, seq, group):
        self.acc, self.conf, self.bits = np.asarray(acc, np.float32), np.asarray(conf, np.float32), np.asarray(bits, float)
        self.n_gt, self.seq, self.group = np.asarray(n_gt), np.asarray(seq), np.asarray(group)
        self.groups = sorted(set(self.group), key=lambda g: (len(str(g)), str(g)))
        self.gidx = {g: i for i, g in enumerate(self.groups)}
        self.F = len(self.seq)
        self.pool = {"train": {}, "test": {}}
        for g in self.groups:
            seqs = list(dict.fromkeys(self.seq[self.group == g]))
            test = seqs[-1] if len(seqs) >= 2 else None
            for pname in ("train", "test"):
                idx = [i for i in range(self.F) if self.group[i] == g and ((self.seq[i] == test) == (pname == "test"))]
                if idx:
                    self.pool[pname][g] = idx

    @classmethod
    def from_files(cls, table_npz, meta_csv):
        z = np.load(table_npz)
        names = [str(n) for n in z["names"]]
        meta = {f"{r['seq']}__{r['key']}": r for r in csv.DictReader(open(meta_csv, newline=""))}
        return cls(z["acc"], z["conf"], z["payload_bytes"].astype(float) * 8.0, [int(meta[n]["n_gt"]) for n in names],
                   [n.split("__")[0] for n in names], [meta[n]["group"] for n in names])

    def groups_in(self, pool):
        return list(self.pool[pool].keys())

    def delta_lidar(self):
        """Measured F1 gain of receiving LiDAR (mask 2) against camera
        ...and radar only (mask 5) at level 0, over frames with ground truth."""
        m = self.n_gt > 0
        return float(self.acc[m, 0, 2].mean() - self.acc[m, 0, 5].mean())


class OffloadingEnv(RailEnv):
    def __init__(self, cfg: Config, data: RealData, seed: int = 0, pool: str = "train"):
        self.data, self.pool = data, pool
        self.G = len(data.groups)
        self.obs_dim = 8 + 1 + self.G
        self.last_conf = 0.6
        super().__init__(cfg, seed)

    def reset(self, seed=None, pool=None, group=None):
        if pool is not None:
            self.pool = pool
        self.gids = None
        super().reset(seed)
        c, d = self.cfg, self.data
        rng = np.random.default_rng((self.seed, 29))
        n = len(self.events)
        groups = d.groups_in(self.pool)
        frames, gids, lst, pos = [], [], None, 0
        for k in range(n):
            if k % c.scene_len == 0:
                g = group if group is not None else groups[int(rng.integers(len(groups)))]
                lst, pos = d.pool[self.pool][g], int(rng.integers(len(d.pool[self.pool][g])))
            frames.append(lst[pos % len(lst)])
            gids.append(g)
            pos += 1
        self.frames, self.gids = np.array(frames), gids
        self.bits = d.bits[self.frames]                          # n, 3 sensors, 3 levels
        self.D = self.bits[:, :, 0].sum(1)
        self.last_conf = 0.6
        self.k = 0
        return self._obs_ext(self._obs())

    def _obs_ext(self, base):
        oh = np.zeros(self.G)
        if getattr(self, "gids", None) is not None and self.k < len(self.gids):
            oh[self.data.gidx[self.gids[self.k]]] = 1.0
        return np.concatenate([base, [self.last_conf], oh])

    # for one upload>>>bandwidth allocation and arrival times
    def _upload(self, d, e, dist, fade):
        c = self.cfg
        B = c.bandwidth_hz / c.n_users
        gain_db = c.h_ref_db - 20.0 * math.log10(max(dist, c.d_min_m) / c.d_ref_m)
        h = 10.0 ** (gain_db / 10.0) * fade
        n0 = 10.0 ** ((c.n0_dbm_hz - 30.0) / 10.0)
        cc = c.p_user_w * h / (B * n0)
        solver = solve_optimal if c.bw_mode == "optimal" else solve_equal
        rho, t_k, _ = solver(d, e, B, cc, c.alpha, c.beta, c.p_user_w)
        tx = t_k - e
        return rho, t_k, tx

    def step(self, action):
        c, d = self.cfg, self.data
        k = self.k
        t, _u = self.events[k]
        levels = [int(round(a)) for a in action[:c.n_mod]]
        b = int(action[c.n_mod] > 0.5)
        C = self.C[k]
        bits = self.bits[k]
        x = self.x_at(t)
        m = int(math.floor(x / c.isd_m + 0.5))
        dist = abs(x - m * c.isd_m)
        sent = [i for i in range(c.n_mod) if levels[i] != SKIP]
        T = E = X = 0.0
        case = 0
        received = [False] * c.n_mod

        if sent:
            dd = np.array([bits[i, levels[i]] for i in sent])
            e = np.array([c.enc_base_s + c.enc_per_level_s * levels[i] for i in sent])
            rho, t_k, tx = self._upload(dd, e, dist, self.fade[k, 0])
            ok = t_k <= c.wait_budget_s
            for j, i in enumerate(sent):
                received[i] = bool(ok[j])
            T_up = float(t_k[ok].max()) if ok.any() else c.wait_budget_s
            E_up = c.p_user_w * float(np.minimum(tx, c.wait_budget_s).sum())
            if ok.any():
                got = [i for i in sent if received[i]]
                d_got = float(sum(bits[i, levels[i]] for i in got))
                comp = c.varsigma0 + (1.0 - c.varsigma0) * math.sqrt(d_got / bits[:, 0].sum())
                C_eff = C * comp
                f = c.f_mec_hz / (self._load(m, t) + 1)
                T2 = C_eff / f
                t_fin = t + T_up + T2
                t_b = self.boundary_time(t, m)
                E = E_up + c.p_mec_w * T2
                if t_b >= t_fin:                                                   # finished inside the coverage
                    T = T_up + T2
                    self.active.setdefault(m, []).append(t_fin)
                elif t_b < t + T_up or not b:                                      # upload again at the next BS
                    case = 1 if t_b < t + T_up else 2
                    wasted_up = min(t_b - t, T_up)
                    wasted_mec = max(t_b - t - T_up, 0.0)
                    E = c.p_user_w * min(wasted_up, E_up / c.p_user_w) + c.p_mec_w * wasted_mec
                    idx = [sent.index(i) for i in got]
                    rho2, t_k2, tx2 = self._upload(dd[idx], e[idx], c.isd_m / 2.0, self.fade[k, 1])
                    T_up2 = float(t_k2.max())
                    m1 = m + 1
                    T22 = C_eff / (c.f_mec_hz / (self._load(m1, t_b) + 1))
                    T = (t_b - t) + T_up2 + T22
                    E += c.p_user_w * float(tx2.sum()) + c.p_mec_w * T22
                    self.active.setdefault(m1, []).append(t_b + T_up2 + T22)
                else:                                                              # migrate the task, relay the result
                    case = 3
                    d_n = c.result_ratio * d_got
                    r_dl = self.rate(c.p_bs_w, c.isd_m / 2.0, self.fade[k, 2])
                    T_mig = d_n / c.r_bh_bps + d_n / r_dl
                    E_mig = c.p_bs_w * d_n / c.r_bh_bps + c.p_bs_w * d_n / r_dl
                    X = c.eps * T_mig + (1.0 - c.eps) * E_mig
                    T = T_up + T2 + T_mig
                    self.active.setdefault(m, []).append(t_fin)
            else:
                T, E = c.wait_budget_s, E_up
        fr = int(self.frames[k])
        mask = sum(1 << i for i in range(c.n_mod) if received[i])
        if mask == 0:
            acc, conf = (1.0 if d.n_gt[fr] == 0 else 0.0), 0.0
        else:
            lv = [levels[i] if received[i] else 0 for i in range(c.n_mod)]
            combo = lv[0] * 9 + lv[1] * 3 + lv[2]
            acc, conf = float(d.acc[fr, combo, mask]), float(d.conf[fr, combo, mask])
        viol = max(T - c.t_max_s, 0.0)
        base = c.alpha * T + c.beta * E + c.lam * X + c.viol_pen * viol
        cost = base + c.eta * (1.0 - acc)
        cost_proxy = base + c.eta * (1.0 - (acc if c.reward_signal == "true" else conf))
        self.last_conf = conf
        info = dict(t=t, T=T, E=E, X=X, acc=acc, conf=conf, cost=cost, cost_proxy=cost_proxy, case=case, levels=levels, b=b,
                    n_recv=sum(received), violated=viol > 0, group=self.gids[k], base=base)
        self.k += 1
        self.done = self.k >= len(self.events)
        return self._obs_ext(self._obs()), -cost_proxy / c.cost_scale, self.done, info
