# -*- coding: utf-8 -*-
"""
Created on Sun Dec 27 01:04:26 2026

@author: Exaud
"""

from __future__ import annotations
from collections import deque
import numpy as np
from config import Config
from mmuac.agents.ddpg import DDPG


class DBAG(DDPG):

    def __init__(self, obs_dim, cfg: Config, discount=0.9, nstep=3, seed=0):
        super().__init__(obs_dim, cfg, discount=discount, seed=seed, act_dim=4)
        self.nstep, self.pending = nstep, deque()

    def _push(self, s_end, done):
        items = list(self.pending)
        G = sum((self.gamma ** i) * it[2] for i, it in enumerate(items))
        self.store(items[0][0], items[0][1], G, s_end, 0.0 if done else 1.0)
        self.buf["d"][(self.ptr - 1) % self.cfg.buffer_size] = 0.0 if done else self.gamma ** len(items)

    def observe(self, s, a, r, s2, done):
        self.pending.append((s, a, r))
        if len(self.pending) == self.nstep:
            self._push(s2, False); self.pending.popleft()
        if done:
            while self.pending:
                self._push(s2, True); self.pending.popleft()

    def update(self):
        c = self.cfg
        if self.n < c.batch:
            return
        idx = self.rng.integers(0, self.n, c.batch)
        s, a, G, s2, disc = (self.buf[k][idx] for k in ("s", "a", "r", "s2", "d"))
        q2 = self.critic_t.forward(np.hstack([s2, self.actor_t.forward(s2)]))[:, 0]
        y = G + disc * q2                                                            # disc = gamma^n (0 at episode end)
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
