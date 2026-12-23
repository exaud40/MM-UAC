# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 21:48:43 2026

@author: Exaud
"""

from __future__ import annotations

import numpy as np


class MLP:
    def __init__(self, sizes, out="linear", lr=1e-3, rng=None):
        rng = rng or np.random.default_rng(0)
        self.out, self.lr = out, lr
        self.W = [rng.normal(0, np.sqrt(2.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.W[-1] *= 0.1
        self.m = [np.zeros_like(p) for p in self.params()]
        self.v = [np.zeros_like(p) for p in self.params()]
        self.t = 0

    def params(self):
        return [p for pair in zip(self.W, self.b) for p in pair]

    def forward(self, x):
        self.cache = [x]
        h = x
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            last = i == len(self.W) - 1
            h = (1.0 / (1.0 + np.exp(-z)) if self.out == "sigmoid" else z) if last else np.maximum(z, 0.0)
            self.cache.append(h)
        return h

    def backward(self, dout):
        """dout = dLoss/d(output). 
        Returns grads aligned with params(), dLoss/dx."""
        grads = [None] * (2 * len(self.W))
        d = dout * (self.cache[-1] * (1.0 - self.cache[-1]) if self.out == "sigmoid" else 1.0)
        for i in reversed(range(len(self.W))):
            grads[2 * i] = self.cache[i].T @ d
            grads[2 * i + 1] = d.sum(axis=0)
            d = d @ self.W[i].T
            if i > 0:
                d = d * (self.cache[i] > 0)
        return grads, d

    def adam(self, grads, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for p, g, m, v in zip(self.params(), grads, self.m, self.v):
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * g * g
            p -= self.lr * (m / (1 - b1 ** self.t)) / (np.sqrt(v / (1 - b2 ** self.t)) + eps)

    def copy_from(self, other, tau):
        for p, q in zip(self.params(), other.params()):
            p *= (1.0 - tau)
            p += tau * q
