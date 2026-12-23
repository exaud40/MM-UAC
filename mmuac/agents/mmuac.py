# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 21:49:39 2026

@author: Exaud
"""

from __future__ import annotations
from collections import deque
import numpy as np
from config import Config
from mmuac.agents.ddpg import ACT_SCALE
from mmuac.agents.nn import MLP


class MMUAC:
    def __init__(self, obs_dim, cfg: Config, gamma=0.0, nstep=3, zeta=0.5, forget=0.995,
                 refit_every=20, window=512, n_random=8, seed=0, batch=64, lr=1e-3, tau=0.01):
        self.cfg, self.gamma, self.nstep, self.zeta = cfg, gamma, nstep, zeta
        self.forget, self.refit_every, self.window = forget, refit_every, window
        self.n_random, self.batch, self.tau = n_random, batch, tau
        self.rng = np.random.default_rng(seed)
        self.obs_dim = obs_dim
        h = cfg.hidden
        in_dim = obs_dim + 13
        self.q = MLP([in_dim, h, h, 1], "linear", lr, self.rng)
        self.q_t = MLP([in_dim, h, h, 1], "linear", lr, self.rng)
        self.q_t.copy_from(self.q, 1.0)
        self.actor = MLP([obs_dim, h, h, 4], "sigmoid", lr, self.rng)
        n = 20000
        self.buf = dict(s=np.zeros((n, obs_dim)), a=np.zeros((n, 4)), G=np.zeros(n), s2=np.zeros((n, obs_dim)),
                        disc=np.zeros(n))
        self.n = self.ptr = self.steps = 0
        self.pending = deque()
        self.phi_dim = h + 1
        self.theta = None
        self.Ainv = None
        self.sigma2 = 1.0
        self.last_best = np.array([1.0, 1.0, 1.0, 1.0])


    # encoding 
    def encode(self, s, acts):
        """s: (obs_dim,) or (K, obs_dim); acts: (K, 4) levels and migration bit -> (K, obs_dim + 13)."""
        K = len(acts)
        s = np.broadcast_to(s, (K, self.obs_dim))
        oh = np.zeros((K, 12))
        for j in range(3):
            oh[np.arange(K), 4 * j + np.clip(acts[:, j].astype(int), 0, 3)] = 1.0
        return np.hstack([s, oh, acts[:, 3:4]])

    def features(self, X):
        self.q.forward(X)
        h2 = self.q.cache[-2]
        return np.hstack([h2, np.ones((len(X), 1))])

    # candidates 
    def candidates(self, obs):
        base = np.round(self.actor.forward(obs[None, :])[0] * ACT_SCALE)
        out = {tuple(base), tuple(np.round(self.last_best))}
        for j in range(3):
            for dlt in (-1, 1):
                c = base.copy()
                c[j] = np.clip(c[j] + dlt, 0, 3)
                out.add(tuple(c))
        c = base.copy()
        c[3] = 1.0 - c[3]
        out.add(tuple(c))
        for _ in range(self.n_random):
            out.add(tuple(np.concatenate([self.rng.integers(0, 4, 3), [self.rng.integers(0, 2)]]).astype(float)))
        return np.array(sorted(out))

    # acting 
    def score(self, X):
        mean = self.q.forward(X)[:, 0]
        if self.theta is None:
            return mean
        phi = self.features(X)
        mean = phi @ self.theta
        var = np.einsum("kd,dk->k", phi, self.Ainv @ phi.T)
        return mean + self.zeta * np.sqrt(np.maximum(self.sigma2 * var, 0.0))

    def act(self, obs, explore=True):
        cands = self.candidates(obs)
        if explore and self.n < self.batch:
            best = cands[self.rng.integers(len(cands))]
        else:
            best = cands[int(np.argmax(self.score(self.encode(obs, cands)))) if explore
                         else int(np.argmax(self.q.forward(self.encode(obs, cands))[:, 0]))]
        self.last_best = best.copy()
        return best

    # learning 
    def observe(self, s, a, r, s2, done):
        self.pending.append((s, a, r))
        if len(self.pending) == self.nstep:
            self._push(s2, done=False)
            self.pending.popleft()
        if done:
            while self.pending:
                self._push(s2, done=True)
                self.pending.popleft()
        self._update()

    def _push(self, s_end, done):
        items = list(self.pending)
        G = sum((self.gamma ** i) * it[2] for i, it in enumerate(items))
        i = self.ptr
        self.buf["s"][i], self.buf["a"][i] = items[0][0], items[0][1] / ACT_SCALE
        self.buf["G"][i], self.buf["s2"][i] = G, s_end
        self.buf["disc"][i] = 0.0 if done else self.gamma ** len(items)
        self.ptr = (i + 1) % len(self.buf["G"])
        self.n = min(self.n + 1, len(self.buf["G"]))

    def _value(self, s2):
        """max over...
        shared random pool + each state's actor action...
        of the target-net mean Q."""
        B = len(s2)
        pool = np.concatenate([self.rng.integers(0, 4, (16, 3)), self.rng.integers(0, 2, (16, 1))], axis=1).astype(float)
        own = np.round(self.actor.forward(s2) * ACT_SCALE)
        best = np.full(B, -np.inf)
        for acts in [pool[j:j + 1].repeat(B, 0) for j in range(len(pool))] + [own]:
            X = np.hstack([s2, self._onehot(acts)])
            best = np.maximum(best, self.q_t.forward(X)[:, 0])
        return best

    def _onehot(self, acts):
        K = len(acts)
        oh = np.zeros((K, 12))
        for j in range(3):
            oh[np.arange(K), 4 * j + np.clip(acts[:, j].astype(int), 0, 3)] = 1.0
        return np.hstack([oh, acts[:, 3:4]])

    def _update(self):
        if self.n < self.batch:
            return
        self.steps += 1
        idx = self.rng.integers(0, self.n, self.batch)
        s, a = self.buf["s"][idx], np.round(self.buf["a"][idx] * ACT_SCALE)
        y = self.buf["G"][idx] + self.buf["disc"][idx] * self._value(self.buf["s2"][idx])
        X = np.hstack([s, self._onehot(a)])
        pred = self.q.forward(X)[:, 0]
        g, _ = self.q.backward((2.0 * np.clip(pred - y, -5.0, 5.0) / self.batch)[:, None])
        self.q.adam(g)
        self.actor.forward(s)
        ga, _ = self.actor.backward(2.0 * (self.actor.cache[-1] - self.buf["a"][idx]) / self.batch)
        self.actor.adam(ga)
        self.q_t.copy_from(self.q, self.tau)
        if self.steps % self.refit_every == 0:
            self._refit()

    def _refit(self):
        m = min(self.n, self.window)
        idx = (self.ptr - 1 - np.arange(m)) % len(self.buf["G"])           # most recent first
        s, a = self.buf["s"][idx], np.round(self.buf["a"][idx] * ACT_SCALE)
        y = self.buf["G"][idx] + self.buf["disc"][idx] * self._value(self.buf["s2"][idx])
        phi = self.features(np.hstack([s, self._onehot(a)]))
        w = self.forget ** np.arange(m)
        A = np.eye(self.phi_dim) + (phi * w[:, None]).T @ phi
        self.Ainv = np.linalg.inv(A)
        self.theta = self.Ainv @ ((phi * w[:, None]).T @ y)
        res = y - phi @ self.theta
        self.sigma2 = max(float(np.average(res ** 2, weights=w)), 1e-3)
