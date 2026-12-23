# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 21:57:54 2026

@author: Exaud
"""

from __future__ import annotations
import numpy as np
from scipy import stats


def boot_ci(d, rng, n=2000):
    
    d = np.asarray(d, float)
    b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def t95(x):
    
    x = np.asarray(x, float)
    return np.nan if len(x) < 2 else stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
