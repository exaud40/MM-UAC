# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 21:46:30 2026

@author: Exaud
"""

import csv, time
from pathlib import Path

import numpy as np

from config import Config, parser
from mmuac.envs import OffloadingEnv, RealData
from mmuac.utils.protocol import EVAL_SEED0, episode_stats, eta_rule


def main():
    a = parser("bandwidth", __doc__).parse_args()
    if a.quick:
        a.ws, a.ns, a.levels, a.eval_episodes, a.ep_len = "5,20", "1,4", "0,2", 2, 60.0
    data = RealData.from_files(a.table, a.meta)
    base0 = Config(ep_len_s=a.ep_len)
    eta = eta_rule(data, base0, a.varrho)[0]
    base = base0.with_overrides(eta=eta, reward_signal="true", viol_pen=a.viol_pen, t_max_s=a.tmax)
    levels = [int(x) for x in a.levels.split(",")]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0, only = time.time(), set(a.only.split(","))
    print(f"eta (fixed) {eta:.3f} | T^max {a.tmax} | levels {levels} | {a.eval_episodes} paired evaluation episodes per point", flush=True)
    with (out / "bandwidth.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sweep", "x", "level", "mode", "episode", "T", "cost", "E", "viol", "acc"]); w.writeheader()
        for tag, vals, make in (("W", a.ws, lambda v: dict(bandwidth_hz=v * 1e6)), ("N", a.ns, lambda v: dict(n_users=int(v)))):
            if tag not in only:
                continue
            for v in [float(x) for x in vals.split(",")]:
                for L in levels:
                    act = np.array([L, L, L, 1.0])
                    summ = {}
                    for mode in ("equal", "optimal"):
                        cfg = base.with_overrides(bw_mode=mode, **make(v))
                        env = OffloadingEnv(cfg, data, 0)
                        for e in range(a.eval_episodes):
                            infos = episode_stats(env, lambda o: act, EVAL_SEED0 + e, "test")
                            g = lambda k: float(np.mean([i[k] for i in infos]))
                            row = dict(sweep=tag, x=v, level=L, mode=mode, episode=e, T=g("T"), cost=g("cost"), E=g("E"), viol=g("violated"), acc=g("acc"))
                            w.writerow(row); summ.setdefault(mode, []).append(row)
                    f.flush()
                    mT = {m: np.mean([r["T"] for r in rs]) for m, rs in summ.items()}
                    mc = {m: np.mean([r["cost"] for r in rs]) for m, rs in summ.items()}
                    print(f"  {tag}={v:g} L{L}: delay equal {mT['equal']:.2f} -> convex {mT['optimal']:.2f} ({100 * (mT['optimal'] - mT['equal']) / mT['equal']:+.1f}%) | "
                          f"cost equal {mc['equal']:.2f} -> convex {mc['optimal']:.2f} ({100 * (mc['optimal'] - mc['equal']) / mc['equal']:+.1f}%)  ({time.time() - t0:.0f}s)", flush=True)
    print(f"done ({time.time() - t0:.0f}s) -> {out}")


if __name__ == "__main__":
    main()
