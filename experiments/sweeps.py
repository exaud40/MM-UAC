# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 21:42:42 2026

@author: Exaud
"""

import csv, time
from pathlib import Path

import numpy as np

from config import Config, parser
from mmuac.envs import OffloadingEnv, RealData
from mmuac.utils.protocol import EVAL_SEED0, eta_rule, live, train

METHODS = ["M-DDPG", "DBAG", "MM-UAC", "MM-UAC (gamma=0.9)", "MM-UAC w/o migration", "MM-UAC random migration"]
TRAINED = (("M-DDPG", dict(kind="mddpg")), ("DBAG", dict(kind="dbag")),
           ("MM-UAC (gamma=0.9)", dict(kind="mmuac", gamma=0.9)), ("MM-UAC", dict(kind="mmuac", gamma=0.0)))


def override_b(pol, mode, rng):
    """Policy that executes the levels of `pol` and replaces the migration bit 
    ... mode 'none': b = 0, otherwise random."""
    def f(o):
        a = np.array(pol(o), float).copy()
        a[3] = 0.0 if mode == "none" else float(rng.integers(0, 2))
        return a
    return f


def run_point(cfg, data, a, ev_s, tag, x, writer, t0):
    for name, spec in TRAINED:
        for sd in range(a.seeds):
            t1 = time.time()
            pol = train(spec["kind"], cfg, data, a.episodes, sd, gamma=spec.get("gamma"))[0]
            ts = time.time() - t1
            writer.writerow(dict(sweep=tag, x=x, method=name, seed=sd, cost=live(cfg, data, pol, ev_s)["cost"], train_s=ts))
            if name == "MM-UAC":
                for nm, mode in (("MM-UAC w/o migration", "none"), ("MM-UAC random migration", "rand")):
                    p2 = override_b(pol, mode, np.random.default_rng(1000 + sd))
                    writer.writerow(dict(sweep=tag, x=x, method=nm, seed=sd, cost=live(cfg, data, p2, ev_s)["cost"], train_s=ts))
    print(f"  {tag}={x}  done ({time.time() - t0:.0f}s)", flush=True)


def episode_costs(env, policy, ev_s):
    c = []
    for s in ev_s:
        o = env.reset(s, pool="test")
        ci = []
        while not env.done:
            o, _, _, i = env.step(policy(o))
            ci.append(i["cost"])
        c.append(ci)
    n = min(len(x) for x in c)
    return np.mean([x[:n] for x in c], axis=0)


def main():
    a = parser("sweeps", __doc__).parse_args()
    if a.quick:
        a.seeds, a.episodes, a.eval_episodes, a.ep_len = 1, 3, 2, 60.0
        a.lams, a.intervals, a.fmecs = "0,1", "5,10", "2,7"
    data = RealData.from_files(a.table, a.meta)
    base0 = Config(ep_len_s=a.ep_len)
    eta = eta_rule(data, base0, a.varrho)[0]
    base = base0.with_overrides(bw_mode="equal", eta=eta, reward_signal="proxy", viol_pen=a.viol_pen, t_max_s=a.tmax)
    ev_s = [EVAL_SEED0 + 300 + 41000 + i for i in range(a.eval_episodes)]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0, only = time.time(), set(a.only.split(","))
    print(f"eta (fixed) {eta:.3f} | varrho {a.varrho} T^max {a.tmax} | {a.seeds} seeds x {a.episodes} episodes", flush=True)
    with (out / "sweeps.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sweep", "x", "method", "seed", "cost", "train_s"]); w.writeheader()
        for tag, vals, key, scale in (("lam", a.lams, "lam", 1.0), ("interval", a.intervals, "interval_s", 1.0), ("fmec", a.fmecs, "f_mec_hz", 1e9)):
            if tag not in only:
                continue
            for v in [float(x) for x in vals.split(",")]:
                run_point(base.with_overrides(**{key: v * scale}), data, a, ev_s, tag, v, w, t0)
                f.flush()
    if "time" in only:
        env, rows = OffloadingEnv(base, data, 0), []
        for name, spec in TRAINED:
            for sd in range(a.seeds):
                pol = train(spec["kind"], base, data, a.episodes, sd, gamma=spec.get("gamma"))[0]
                variants = {name: pol}
                if name == "MM-UAC":
                    variants["MM-UAC w/o migration"] = override_b(pol, "none", np.random.default_rng(7))
                    variants["MM-UAC random migration"] = override_b(pol, "rand", np.random.default_rng(8))
                for nm, p in variants.items():
                    rows.append((nm, sd, episode_costs(env, p, ev_s)))
        with (out / "time_curves.csv").open("w", newline="") as f:
            w = csv.writer(f); w.writerow(["method", "seed", "task_index", "time_s", "cost"])
            for nm, sd, v in rows:
                for k, cv in enumerate(v):
                    w.writerow([nm, sd, k, (k + 1) * base.interval_s, float(cv)])
        print("time curves written", flush=True)
    print(f"done ({time.time() - t0:.0f}s) -> {out}")


if __name__ == "__main__":
    main()
