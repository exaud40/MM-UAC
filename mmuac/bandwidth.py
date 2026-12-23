# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 21:47:21 2026

@author: Exaud
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

RHO_MIN = 1e-5


def rate(rho, B, c):
    rho = np.maximum(rho, RHO_MIN)
    return rho * B * np.log2(1.0 + c / rho)


def objective(rho, d, e, B, c, alpha, beta, p):
    t_k = e + d / rate(rho, B, c)
    return alpha * float(np.max(t_k)) + beta * float(np.sum(p * d / rate(rho, B, c))), t_k


def solve_equal(d, e, B, c, alpha, beta, p):
    n = len(d)
    rho = np.full(n, 1.0 / n)
    f, t_k = objective(rho, d, e, B, c, alpha, beta, p)
    return rho, t_k, f


def solve_optimal(d, e, B, c, alpha, beta, p):
    """Epigraph form solved with SLSQP, started from the equal split...problem is convex."""
    d, e = np.asarray(d, float), np.asarray(e, float)
    n = len(d)
    if n == 1:
        rho = np.array([1.0])
        f, t_k = objective(rho, d, e, B, c, alpha, beta, p)
        return rho, t_k, f
    rho0 = np.full(n, 1.0 / n)
    t0 = float(np.max(e + d / rate(rho0, B, c)))
    scale = max(t0, 1e-6)
    x0 = np.concatenate([rho0, [t0 / scale]])

    def fun(x):
        r = np.maximum(x[:n], RHO_MIN)
        # `/ scale * scale` is mathematically a no-op; it is kept so that floating-point results stay identical to those reported.
        return alpha * x[n] * scale + beta * float(np.sum(p * d / rate(r, B, c))) / scale * scale

    cons = [{"type": "ineq", "fun": lambda x: 1.0 - np.sum(x[:n])},
            {"type": "ineq", "fun": lambda x: x[n] * scale - (e + d / rate(np.maximum(x[:n], RHO_MIN), B, c))}]
    bnds = [(RHO_MIN, 1.0)] * n + [(0.0, None)]
    res = minimize(fun, x0, method="SLSQP", bounds=bnds, constraints=cons,
                   options={"maxiter": 100, "ftol": 1e-9})
    rho = np.clip(res.x[:n], RHO_MIN, 1.0)
    rho = rho / max(rho.sum(), 1.0)
    f, t_k = objective(rho, d, e, B, c, alpha, beta, p)
    f_eq, _ = objective(np.full(n, 1.0 / n), d, e, B, c, alpha, beta, p)
    if f_eq < f:                                   # safeguard: never return something worse than equal
        rho = np.full(n, 1.0 / n)
        f, t_k = f_eq, e + d / rate(rho, B, c)
    return rho, t_k, f


def check_convexity(trials: int = 2000, seed: int = 0) -> dict:
    
    rng = np.random.default_rng(seed)
    viol, worst = 0, 0.0
    gaps, gains = [], []
    for _ in range(trials):
        n = int(rng.integers(2, 4))
        d = rng.uniform(1e6, 2e7, n)
        e = rng.uniform(0.0, 0.1, n)
        B = rng.uniform(2e6, 1e7)
        c = 10 ** rng.uniform(-1.5, 2.0)
        alpha, beta, p = rng.uniform(0.2, 2.0), rng.uniform(0.0, 1.0), rng.uniform(0.1, 1.0)
        a = rng.dirichlet(np.ones(n))
        b = rng.dirichlet(np.ones(n))
        fa, _ = objective(a, d, e, B, c, alpha, beta, p)
        fb, _ = objective(b, d, e, B, c, alpha, beta, p)
        fm, _ = objective(0.5 * (a + b), d, e, B, c, alpha, beta, p)
        excess = fm - 0.5 * (fa + fb)
        worst = max(worst, excess / max(abs(fa) + abs(fb), 1e-12))
        viol += excess > 1e-9 * (abs(fa) + abs(fb))
        
        
    for _ in range(60):
        n = 3
        d = rng.uniform(1e6, 2e7, n)
        e = rng.uniform(0.0, 0.1, n)
        B, c = rng.uniform(2e6, 1e7), 10 ** rng.uniform(-1.0, 1.5)
        alpha, beta, p = 1.0, 0.2, 0.5
        _, _, fo = solve_optimal(d, e, B, c, alpha, beta, p)
        _, _, fe = solve_equal(d, e, B, c, alpha, beta, p)
        best = min(objective(r, d, e, B, c, alpha, beta, p)[0] for r in rng.dirichlet(np.ones(n), 4000))
        gaps.append((fo - best) / best)
        gains.append((fe - fo) / fe)
    return dict(midpoint_violations=int(viol), trials=trials, worst_relative_excess=float(worst),
                solver_vs_bruteforce_max_gap=float(np.max(gaps)),
                mean_gain_over_equal=float(np.mean(gains)), max_gain_over_equal=float(np.max(gains)))


if __name__ == "__main__":
    print(check_convexity())
