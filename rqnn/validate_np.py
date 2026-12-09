#!/usr/bin/env python3
"""Checks of rqnn_np: (1) the state against an independent dense-matrix construction of the same gate sequence,
(2) the adjoint gradient against central finite differences, for small random circuits."""
import math, sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__file__))
from rqnn_np import Circuit, _rx, _ry, _rz

I2 = np.eye(2)


def kron_one(n, q, m):
    out = np.array([[1.0 + 0j]])
    for k in range(n):
        out = np.kron(out, m if k == q else I2)
    return out


def ctl(n, c, t, m):
    P0, P1 = np.diag([1, 0]).astype(complex), np.diag([0, 1]).astype(complex)
    return kron_one(n, c, P0) + kron_one(n, c, P1) @ kron_one(n, t, m)


def dense(c, p, u):
    """One sample, full 2^n x 2^n matrices, wire 0 = most significant bit."""
    n = c.n; g, l, e = c.split(p)
    psi = np.zeros(2 ** n, complex); psi[0] = 1
    for t in range(c.T):
        x = u[t]
        for q in range(n):
            m = _rz(np.array(g[t, q, 1] * math.acos(2 * x[q] - 1))) @ _rx(np.array(g[t, q, 0] * x[q] * math.pi / 2))
            psi = kron_one(n, q, m) @ psi
        if c.entangle:
            for i, j in c.zz:
                th = g[t, i, 0] * g[t, j, 0] * x[i] * x[j] * math.pi
                zz = kron_one(n, i, np.diag([1, -1])) @ kron_one(n, j, np.diag([1, -1]))
                psi = np.diag(np.exp(-1j * th / 2 * np.diag(zz))) @ psi
        for q in range(n):
            psi = kron_one(n, q, _rz(np.array(l[t, q, 1])) @ _ry(np.array(l[t, q, 0]))) @ psi
        if c.entangle:
            for k, (a, b) in enumerate(c.edges):
                psi = ctl(n, a, b, _ry(np.array(e[t, k, 0]))) @ psi
                psi = ctl(n, a, b, _rz(np.array(e[t, k, 1]))) @ psi
    return psi


def main():
    r = np.random.default_rng(0); worst_s = worst_g = 0.0
    for n, pairs in ((2, [(0, 1)]), (3, [(0, 2), (1, 0)]), (4, [(0, 1), (2, 3), (3, 1)])):
        for ent in (True, False):
            c = Circuit(n, pairs, pairs, entangle=ent)
            p = c.init(1) + r.normal(0, .3, c.n_par)
            U = r.uniform(.01, .99, (5, 3, n))
            st = c.state(p, U)
            ref = np.stack([dense(c, p, U[b]) for b in range(len(U))])
            worst_s = max(worst_s, np.abs(st - ref).max())
            dz = r.normal(size=(5, n))
            _, gr = c.value_and_grad(p, U, dz)
            fd = np.zeros_like(p); h = 1e-6
            for k in range(len(p)):
                a, b = p.copy(), p.copy(); a[k] += h; b[k] -= h
                fd[k] = ((c.expz(a, U) * dz).sum() - (c.expz(b, U) * dz).sum()) / (2 * h)
            worst_g = max(worst_g, np.abs(gr - fd).max() / max(1, np.abs(fd).max()))
    print(f"max |state - dense| = {worst_s:.2e}; max relative gradient error = {worst_g:.2e}")
    assert worst_s < 1e-10 and worst_g < 1e-6


if __name__ == "__main__":
    main()
