# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 21:58:23 2026

@author: Exaud
"""

from __future__ import annotations
import itertools
import numpy as np
from config import SKIP, Config
from mmuac.agents import DBAG, DDPG, MMUAC, to_env_action
from mmuac.envs import OffloadingEnv, RealData

EVAL_SEED0, STATIC_SEED0 = 90000, 70000
ACTIONS = [np.array([*lv, float(b)]) for lv in itertools.product(range(4), repeat=3) for b in (0, 1)]
METHODS = ("mddpg", "ddpg", "dbag", "mmuac")


def to_mddpg(a):
    """M-DDPG policy: every sensor at level 0, 
    ...the migration bit from the first actor output."""
    return np.array([0, 0, 0, float(a[0] > 0.5)])


def episode_stats(env, policy, seed, pool):
    o = env.reset(seed, pool=pool)
    infos = []
    while not env.done:
        o, _, _, i = env.step(policy(o))
        infos.append(i)
    return infos


def live(cfg, data, policy, seeds):
    """Run `policy` on the test episodes `seeds`; 
    returns mean metrics and the per-episode mean cost."""
    env = OffloadingEnv(cfg, data, 0)
    infos, ep_costs = [], []
    for s in seeds:
        o = env.reset(s, pool="test")
        n0 = len(infos)
        while not env.done:
            o, _, _, i = env.step(policy(o))
            infos.append(i)
        ep_costs.append(float(np.mean([x["cost"] for x in infos[n0:]])))
    g = lambda k: float(np.mean([x[k] for x in infos]))
    return dict(cost=g("cost"), acc=g("acc"), T=g("T"), viol=g("violated"), sent=float(np.mean([x["n_recv"] > 0 for x in infos])),
                ep=np.array(ep_costs))


def evaluate(cfg, data, policy, eval_eps):
    """Mean metrics of `policy` on the first `eval_eps` evaluation episodes of the test pool."""
    env = OffloadingEnv(cfg, data, 0)
    infos = [i for e in range(eval_eps) for i in episode_stats(env, policy, EVAL_SEED0 + e, "test")]
    g = lambda k: float(np.mean([x[k] for x in infos]))
    return dict(cost=g("cost"), acc=g("acc"), T=g("T"), E=g("E"), X=g("X"), viol=g("violated"), n_recv=g("n_recv"), n=len(infos))


def make_agent(kind: str, obs_dim: int, cfg: Config, seed: int, discount=None, gamma=None):
    """kind: 'mddpg' | 'ddpg' | 'dbag' | 'mmuac'. `discount` is the DDPG discount, `gamma` the discount of the MM-UAC target."""
    if kind == "mmuac":
        return MMUAC(obs_dim, cfg, seed=seed, **({} if gamma is None else {"gamma": gamma}))
    if kind == "dbag":
        return DBAG(obs_dim, cfg, seed=seed)
    return DDPG(obs_dim, cfg, discount=discount, seed=seed, act_dim=1 if kind == "mddpg" else 4)


def train(kind, cfg, data, episodes, seed, discount=None, gamma=None):
    """Train one learner online on the training pool; returns the greedy policy and the mean cost per training episode."""
    env = OffloadingEnv(cfg, data, seed)
    ag = make_agent(kind, env.obs_dim, cfg, seed, discount, gamma)
    conv = to_mddpg if kind == "mddpg" else to_env_action
    curve = []
    for ep in range(episodes):
        noise = cfg.noise_start + (cfg.noise_end - cfg.noise_start) * ep / max(episodes - 1, 1)
        o, costs = env.reset(seed * 1000 + ep, pool="train"), []
        while not env.done:
            if kind == "mmuac":
                a = ag.act(o)
                o2, r, d, info = env.step(a)
                ag.observe(o, a, r, o2, d)
            elif kind == "dbag":
                a = ag.act(o, noise)
                o2, r, d, info = env.step(conv(a))
                ag.observe(o, a, r, o2, d)
                ag.update()
            else:
                a = ag.act(o, noise)
                o2, r, d, info = env.step(conv(a))
                ag.store(o, a, r, o2, d)
                ag.update()
            o = o2
            costs.append(info["cost"])
        curve.append(float(np.mean(costs)))
    pol = (lambda o: ag.act(o, explore=False)) if kind == "mmuac" else (lambda o: conv(ag.act(o)))
    return pol, curve


def eta_rule(data: RealData, base_cfg: Config, k: float):
    """Accuracy weight eta = k * base_ref / delta, where delta is the measured F1 gain of LiDAR and base_ref the mean non-accuracy
    cost of the reference action 'LiDAR at level 1, migrate' on training episodes; k = 1 puts the value of accuracy at break-even."""
    env = OffloadingEnv(base_cfg.with_overrides(bw_mode="equal"), data, 0)
    ref = np.array([SKIP, 1, SKIP, 1.0])
    base = np.mean([i["base"] for e in range(3) for i in episode_stats(env, lambda o: ref, STATIC_SEED0 + 50 + e, "train")])
    return k * base / data.delta_lidar(), base


def collect(env, seeds, pool):
    """Run every one of the 128 fixed actions on the same episodes; returns the cost of every task for every action (128, tasks),
    the two action-independent features of every task and its episode seed."""
    cols, ref = [], None
    for act in ACTIONS:
        c, f, e = [], [], []
        for s in seeds:
            o = env.reset(s, pool=pool)
            while not env.done:
                f.append((o[1], o[7]))
                e.append(s)
                o, _, _, i = env.step(act)
                c.append(i["cost"])
        cols.append(np.array(c))
        f, e = np.array(f), np.array(e)
        if ref is None:
            ref = (f, e)
        else:
            assert np.allclose(ref[0], f), "state features depend on the action"
    return np.vstack(cols), ref[0], ref[1]
