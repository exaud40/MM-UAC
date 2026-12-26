# -*- coding: utf-8 -*-
"""
Created on Sat Dec 26 14:04:09 2026

@author: Exaud
"""

import math
import numpy as np
from __future__ import annotations
from config import Config

OBS_DIM = 8
GRID_DT = 0.05
HORIZON_S = 700.0


class RailEnv:
    def __init__(self, cfg: Config, seed: int = 0):
        self.cfg = cfg
        self.seed = seed
        self._build_path()
        self.reset(seed)

 
    def _build_path(self):
        c = self.cfg
        t = np.arange(0.0, HORIZON_S, GRID_DT)
        vmax = c.speed_max_kmh / 3.6
        self.v_grid = vmax * (0.5 - 0.5 * np.cos(2.0 * math.pi * t / c.speed_period_s))
        self.x_grid = np.cumsum(self.v_grid) * GRID_DT
        self.vmax = vmax

    def x_at(self, t: float) -> float:
        return float(self.x_grid[min(int(t / GRID_DT), len(self.x_grid) - 1)])

    def v_at(self, t: float) -> float:
        return float(self.v_grid[min(int(t / GRID_DT), len(self.v_grid) - 1)])

    def boundary_time(self, t: float, m: int) -> float:
        """First time >= t at which the train reaches the cell edge (m + 0.5) * ISD."""
        xb = (m + 0.5) * self.cfg.isd_m
        i0 = min(int(t / GRID_DT), len(self.x_grid) - 1)
        idx = int(np.searchsorted(self.x_grid[i0:], xb, side="left"))
        if i0 + idx >= len(self.x_grid):
            return math.inf
        return (i0 + idx) * GRID_DT

    # channel
    def rate(self, p_w: float, dist_m: float, fade: float) -> float:
        """Rate of a link that uses the bandwidth share B = W / N of one train."""
        c = self.cfg
        gain_db = c.h_ref_db - 20.0 * math.log10(max(dist_m, c.d_min_m) / c.d_ref_m)
        h = 10.0 ** (gain_db / 10.0) * fade
        b = c.bandwidth_hz / c.n_users
        n0 = 10.0 ** ((c.n0_dbm_hz - 30.0) / 10.0)
        return b * math.log2(1.0 + p_w * h / (b * n0))

    def mean_gain_norm(self, dist_m: float) -> float:
        c = self.cfg
        g = c.h_ref_db - 20.0 * math.log10(max(dist_m, c.d_min_m) / c.d_ref_m)
        return float(np.clip((g + 75.0) / 40.0, 0.0, 1.0))

    #  episode 
    def reset(self, seed: int | None = None) -> np.ndarray:
        c = self.cfg
        if seed is not None:
            self.seed = seed
        rng = np.random.default_rng(self.seed)
        ev = []
        for u in range(c.n_users):
            phase = (u + rng.random()) * c.interval_s / c.n_users
            ev += [(phase + k * c.interval_s, u) for k in range(int((c.ep_len_s - phase) // c.interval_s) + 1)
                   if phase + k * c.interval_s < c.ep_len_s]
        ev.sort()
        self.events = ev
        n = len(ev)
        self.D = rng.uniform(*c.d_bits, size=n)
        self.C = rng.uniform(*c.c_cycles, size=n)
        # Rayleigh power fading, floored at -10 dB so that a single deep fade cannot produce an upload of 1e4 s
        self.fade = np.maximum(rng.exponential(1.0, size=(n, 3)), 0.1)
        self.active: dict[int, list[float]] = {}
        self.k = 0
        self.done = n == 0
        return self._obs()

    def _load(self, m: int, t: float) -> int:
        lst = [f for f in self.active.get(m, []) if f > t]
        self.active[m] = lst
        return len(lst)

    def _obs(self) -> np.ndarray:
        if self.k >= len(self.events):
            return np.zeros(OBS_DIM)
        c = self.cfg
        t, _ = self.events[self.k]
        x = self.x_at(t)
        m = int(math.floor(x / c.isd_m + 0.5))
        d = abs(x - m * c.isd_m)
        tb = self.boundary_time(t, m) - t
        return np.array([
            d / (c.isd_m / 2.0),
            min(tb, 30.0) / 30.0,
            self.v_at(t) / self.vmax,
            (self.D[self.k] - c.d_bits[0]) / (c.d_bits[1] - c.d_bits[0]),
            (self.C[self.k] - c.c_cycles[0]) / (c.c_cycles[1] - c.c_cycles[0]),
            self._load(m, t) / c.n_users,
            self._load(m + 1, t) / c.n_users,
            self.mean_gain_norm(d),
        ])
