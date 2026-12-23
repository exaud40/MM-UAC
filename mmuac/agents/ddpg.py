# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 21:51:18 2026

@author: Exaud
"""

from __future__ import annotations
import numpy as np
from config import Config
from mmuac.agents.nn import MLP

ACT_SCALE = np.array([3.0, 3.0, 3.0, 1.0])

def to_env_action(a):
 
    a = np.asarray(a, float)
    return np.concatenate([np.round(3.0 * a[:3]), [float(a[3] > 0.5)]])


class DDPG:
    def __init__(self, obs_dim, cfg: Config, discount=None, seed=0, act_dim=4):
        self.cfg, self.act_dim = cfg, act_dim
        self.gamma = cfg.discount if discount is None else discount
        rng = np.random.default_rng(seed)
        self.rng = rng
        h = cfg.hidden
        mk = lambda sizes, out, lr: MLP(sizes, out, lr, rng)
        self.actor = mk([obs_dim, h, h, act_dim], "sigmoid", cfg.lr_actor)
        self.critic = mk([obs_dim + act_dim, h, h, 1], "linear", cfg.lr_critic)
        self.actor_t = mk([obs_dim, h, h, act_dim], "sigmoid", cfg.lr_actor)
        self.critic_t = mk([obs_dim + act_dim, h, h, 1], "linear", cfg.lr_critic)
        self.actor_t.copy_from(self.actor, 1.0)
        self.critic_t.copy_from(self.critic, 1.0)
        n = cfg.buffer_size
        self.buf = dict(s=np.zeros((n, obs_dim)), a=np.zeros((n, act_dim)), r=np.zeros(n),
                        s2=np.zeros((n, obs_dim)), d=np.zeros(n))
        self.n = self.ptr = 0

    def act(self, obs, noise=0.0):
        a = self.actor.forward(obs[None, :])[0]
        if noise > 0:
            a = np.clip(a + self.rng.normal(0, noise, self.act_dim), 0.0, 1.0)
        return a

    def store(self, s, a, r, s2, d):
        i = self.ptr
        self.buf["s"][i], self.buf["a"][i], self.buf["r"][i] = s, a, r
        self.buf["s2"][i], self.buf["d"][i] = s2, float(d)
        self.ptr = (i + 1) % self.cfg.buffer_size
        self.n = min(self.n + 1, self.cfg.buffer_size)

    def update(self):
        c = self.cfg
        if self.n < c.batch:
            return
        idx = self.rng.integers(0, self.n, c.batch)
        s, a, r, s2, d = (self.buf[k][idx] for k in ("s", "a", "r", "s2", "d"))
        q2 = self.critic_t.forward(np.hstack([s2, self.actor_t.forward(s2)]))[:, 0]
        y = r + self.gamma * (1.0 - d) * q2
        q = self.critic.forward(np.hstack([s, a]))[:, 0]
        g, _ = self.critic.backward((2.0 * (q - y) / c.batch)[:, None])
        self.critic.adam(g)
        am = self.actor.forward(s)
        self.critic.forward(np.hstack([s, am]))
        _, dx = self.critic.backward(np.full((c.batch, 1), -1.0 / c.batch))
        ga, _ = self.actor.backward(dx[:, -self.act_dim:])
        self.actor.adam(ga)
        self.actor_t.copy_from(self.actor, c.tau)
        self.critic_t.copy_from(self.critic, c.tau)
