# -*- coding: utf-8 -*-
"""
Created on Sat Dec 26 14:01:56 2026

@author: Exaud
"""

"""Interval estimates used by the experiments."""
import numpy as np
from scipy import stats
from __future__ import annotations




def boot_ci(d, rng, n=2000):
    d = np.asarray(d, float)
    b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def t95(x):
    x = np.asarray(x, float)
    return np.nan if len(x) < 2 else stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
