# -*- coding: utf-8 -*-
"""
Created on Sat Dec 26 13:59:46 2026

@author: Exaud
"""

import csv, time
from pathlib import Path
import numpy as np
from config import Config, parser
from mmuac.envs import OffloadingEnv, RealData
from mmuac.utils.protocol import ACTIONS, EVAL_SEED0, collect, eta_rule, live, train
from mmuac.utils.stats import boot_ci, t95

LEARNERS = (("M-DDPG", dict(kind="mddpg")), ("DDPG", dict(kind="ddpg", discount=0.9)),
            ("DBAG", dict(kind="dbag")), ("MM-UAC", dict(kind="mmuac", gamma=0.0)))


def main():
    a = parser("online_learning", __doc__).parse_args()
    if a.quick:
        a.seeds, a.episodes, a.eval_episodes, a.ep_len = 2, 3, 2, 60.0
    data = RealData.from_files(a.table, a.meta)
    base0 = Config(ep_len_s=a.ep_len)
    ev_s = [EVAL_SEED0 + 300 + a.seed_offset + i for i in range(a.eval_episodes)]
    rng, rows, t0 = np.random.default_rng(0), [], time.time()
    print(f"bandwidth {a.bw} | {a.episodes} online episodes x {a.seeds} seeds | {a.eval_episodes} evaluation episodes", flush=True)
    for rho in [float(x) for x in a.varrho.split(",")]:
        eta = eta_rule(data, base0, rho)[0]
        for tmax in [float(x) for x in a.tmax.split(",")]:
            cfg = base0.with_overrides(bw_mode=a.bw, eta=eta, reward_signal=a.signal, viol_pen=a.viol_pen, t_max_s=tmax)
            env = OffloadingEnv(cfg, data, 0)
            C, _, epi = collect(env, ev_s, "test")                       # cost of the 128 actions on the test episodes
            best = int(np.argmin(C.mean(1)))
            h_ep = np.array([C[best][epi == s].mean() for s in ev_s])
            h = float(h_ep.mean())
            print(f"\n varrho {rho:g} T^max {tmax:g} | HINDSIGHT-BEST {[int(x) for x in ACTIONS[best]]} cost {h:.2f}", flush=True)
            for name, spec in LEARNERS:
                kw = {k: v for k, v in spec.items() if k != "kind"}
                res = [live(cfg, data, train(spec["kind"], cfg, data, a.episodes, sd, **kw)[0], ev_s) for sd in range(a.seeds)]
                c = np.array([r["cost"] for r in res])
                ep_l = np.mean([r["ep"] for r in res], axis=0)
                d, lo, hi = boot_ci((ep_l - h_ep) / h, rng)
                verdict = "lower than hindsight-best" if hi < 0 else (f"non-inferior ({100 * a.margin:g}%)" if hi <= a.margin else "not shown")
                print(f"     {name:8s} cost {c.mean():7.2f} +/- {t95(c):5.2f} | excess {100 * d:+.1f}% [{100 * lo:+.1f}, {100 * hi:+.1f}] -> {verdict}  ({time.time() - t0:.0f}s)", flush=True)
                rows.append(dict(varrho=rho, tmax=tmax, method=name, cost=float(c.mean()), hindsight=h, rel=float(d), rel_lo=float(lo), rel_hi=float(hi), verdict=verdict))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with (out / "online_learning.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("done ->", out)


if __name__ == "__main__":
    main()
