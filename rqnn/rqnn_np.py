"""Exact batched state-vector simulator of the regression circuit in NumPy, with an adjoint (reverse-mode) gradient.
Same gate sequence, parameter layout, initialisation and training objective as rqnn_torch.py; it replaces it where
PyTorch is not installed. Trained by L-BFGS-B (SciPy) with the parameter bounds of the original model.
Validated against a dense-matrix reference and finite differences in validate_np.py."""
from __future__ import annotations
import math
import numpy as np
from scipy.optimize import minimize

import os
CT = np.complex64 if os.environ.get("RQNN_FP32") else np.complex128
HALF = math.pi


def _rx(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    m = np.empty(t.shape + (2, 2), CT)
    m[..., 0, 0] = c; m[..., 0, 1] = -1j * s; m[..., 1, 0] = -1j * s; m[..., 1, 1] = c
    return m


def _ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    m = np.empty(t.shape + (2, 2), CT)
    m[..., 0, 0] = c; m[..., 0, 1] = -s; m[..., 1, 0] = s; m[..., 1, 1] = c
    return m


def _rz(t):
    m = np.zeros(t.shape + (2, 2), CT)
    m[..., 0, 0] = np.exp(-0.5j * t); m[..., 1, 1] = np.exp(0.5j * t)
    return m


X = np.array([[0, 1], [1, 0]], CT); Y = np.array([[0, -1j], [1j, 0]], CT); Z = np.array([[1, 0], [0, -1]], CT)


class Circuit:
    def __init__(self, n, zz_pairs, edges, n_steps=3, entangle=True):
        self.n, self.zz, self.edges, self.T, self.entangle = n, tuple(zz_pairs), tuple(edges), n_steps, entangle
        idx = np.arange(2 ** n)
        self.bits = np.stack([(idx >> (n - 1 - q)) & 1 for q in range(n)], 0).astype(float)
        self.sign = 1 - 2 * self.bits                      # [n, 2^n]
        self.n_gamma = n_steps * n * 2
        self.n_local = n_steps * n * 2
        self.n_ent = n_steps * len(self.edges) * 2
        self.n_par = self.n_gamma + self.n_local + self.n_ent

    def split(self, p):
        a = self.n_gamma
        return (p[:a].reshape(self.T, self.n, 2), p[a:a + self.n_local].reshape(self.T, self.n, 2),
                p[a + self.n_local:].reshape(self.T, len(self.edges), 2))

    # ---- elementary operations on a batch of states st[B, 2^n] -------------------------------------------
    def _one(self, st, q, m):
        """m: [B,2,2] (per sample) or [2,2] (shared) applied to qubit q."""
        B, n = st.shape[0], self.n
        s = st.reshape(B, 2 ** q, 2, 2 ** (n - q - 1))
        s0, s1 = s[:, :, 0], s[:, :, 1]
        if m.ndim == 2:
            a, b, c, d = m[0, 0], m[0, 1], m[1, 0], m[1, 1]
        else:
            a, b, c, d = (m[:, i, j][:, None, None] for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)))
        out = np.empty_like(s)
        out[:, :, 0] = a * s0 + b * s1
        out[:, :, 1] = c * s0 + d * s1
        return out.reshape(B, -1)

    def _rho(self, lam, st, q):
        """rho[b, i, j] = sum over other qubits of conj(lam_i) psi_j, so that <lam|(M x I)|psi>_b = sum_ij rho_ij M_ij."""
        B, n = st.shape[0], self.n
        L = lam.reshape(B, 2 ** q, 2, -1); S = st.reshape(B, 2 ** q, 2, -1)
        r = np.empty((B, 2, 2), CT)
        for i in range(2):
            for j in range(2):
                r[:, i, j] = np.einsum("blr,blr->b", np.conj(L[:, :, i]), S[:, :, j])
        return r

    def _ctl(self, st, c, t, m, offdiag_zero=False):
        """Controlled 2x2 m on target t when control c is 1. With offdiag_zero the control-0 block is set to 0 (derivative)."""
        B, n = st.shape[0], self.n
        s = st.reshape((B,) + (2,) * n)
        out = np.zeros_like(s) if offdiag_zero else s.copy()
        sl1 = [slice(None)] * (n + 1); sl1[c + 1] = 1
        sub = s[tuple(sl1)]                                  # control fixed at 1: target axis index shifts if t > c
        ta = t + 1 if t < c else t
        sub = np.moveaxis(sub, ta, -1)
        sub = sub @ m.T
        out[tuple(sl1)] = np.moveaxis(sub, -1, ta)
        return out.reshape(B, -1)

    # ---- program: list of (kind, data) built for the given parameters and inputs -------------------------
    def _program(self, p, U):
        g, l, e = self.split(p)
        B, n = U.shape[0], self.n
        prog = []
        for t in range(self.T):
            u = U[:, t]
            rxa = u * (math.pi / 2)
            rza = np.arccos(np.clip(2 * u - 1, -1, 1))
            for q in range(n):
                prog.append(("data", t, q, rxa[:, q], rza[:, q]))
            if self.entangle:
                for i, j in self.zz:
                    prog.append(("zz", t, i, j, u[:, i] * u[:, j] * math.pi))
            for q in range(n):
                prog.append(("local", t, q))
            if self.entangle:
                for k, (c, tg) in enumerate(self.edges):
                    prog.append(("cry", t, k, c, tg))
                    prog.append(("crz", t, k, c, tg))
        return prog

    def _mat(self, op, g, l, e):
        k = op[0]
        if k == "data":
            _, t, q, rxa, rza = op
            return _rz(g[t, q, 1] * rza) @ _rx(g[t, q, 0] * rxa)
        if k == "local":
            _, t, q = op
            return _rz(np.array(l[t, q, 1])) @ _ry(np.array(l[t, q, 0]))
        if k == "cry":
            return _ry(np.array(e[op[1], op[2], 0]))
        if k == "crz":
            return _rz(np.array(e[op[1], op[2], 1]))

    def _apply(self, st, op, g, l, e, dagger=False):
        k = op[0]
        if k == "zz":
            _, t, i, j, w = op
            th = g[t, i, 0] * g[t, j, 0] * w
            ph = self.sign[i] * self.sign[j]
            return st * np.exp((1j if dagger else -1j) * (th[:, None] / 2) * ph[None])
        m = self._mat(op, g, l, e)
        if dagger:
            m = np.conj(np.swapaxes(m, -1, -2))
        if k in ("data", "local"):
            return self._one(st, op[2], m)
        return self._ctl(st, op[3], op[4], m)

    def state(self, p, U):
        p = np.asarray(p, float); U = np.asarray(U, float)
        g, l, e = self.split(p)
        st = np.zeros((U.shape[0], 2 ** self.n), CT); st[:, 0] = 1
        for op in self._program(p, U):
            st = self._apply(st, op, g, l, e)
        return st

    def expz(self, p, U):
        st = self.state(p, U)
        return (st.real ** 2 + st.imag ** 2) @ self.sign.T

    def value_and_grad(self, p, U, dz):
        """z = expz(p, U); returns z and dL/dp for dL/dz_q[b] = dz[b, q] (adjoint method). dz may be a function of z."""
        p = np.asarray(p, float); U = np.asarray(U, float)
        g, l, e = self.split(p)
        prog = self._program(p, U)
        st = np.zeros((U.shape[0], 2 ** self.n), CT); st[:, 0] = 1
        keep = []
        for op in prog:
            keep.append(st)
            st = self._apply(st, op, g, l, e)
        z = (st.real ** 2 + st.imag ** 2) @ self.sign.T
        if callable(dz):
            dz = dz(z)
        lam = (dz @ self.sign) * st                          # dL/d(conj psi) up to the factor 2 used below
        gg, gl, ge = np.zeros_like(g), np.zeros_like(l), np.zeros_like(e)
        for op in reversed(prog):
            st = keep.pop()                                  # state before op
            k = op[0]
            if k == "data":
                _, t, q, rxa, rza = op
                a0, a1 = g[t, q, 0] * rxa, g[t, q, 1] * rza
                RX, RZ = _rx(a0), _rz(a1)
                d0 = RZ @ (-0.5j * (X @ RX)) * rxa[:, None, None]
                d1 = (-0.5j * (Z @ RZ)) @ RX * rza[:, None, None]
                rho = self._rho(lam, st, q)
                gg[t, q, 0] += 2 * np.real(np.sum(rho * d0))
                gg[t, q, 1] += 2 * np.real(np.sum(rho * d1))
            elif k == "zz":
                _, t, i, j, w = op
                th = g[t, i, 0] * g[t, j, 0] * w
                ph = self.sign[i] * self.sign[j]
                after = st * np.exp(-1j * (th[:, None] / 2) * ph[None])
                dth = 2 * np.real(np.sum(np.conj(lam) * (-0.5j * ph[None]) * after, 1))   # per sample
                gg[t, i, 0] += np.sum(dth * g[t, j, 0] * w)
                gg[t, j, 0] += np.sum(dth * g[t, i, 0] * w)
            elif k == "local":
                _, t, q = op
                RY, RZ = _ry(np.array(l[t, q, 0])), _rz(np.array(l[t, q, 1]))
                rho = self._rho(lam, st, q).sum(0)
                gl[t, q, 0] += 2 * np.real(np.sum(rho * (RZ @ (-0.5j * (Y @ RY)))))
                gl[t, q, 1] += 2 * np.real(np.sum(rho * ((-0.5j * (Z @ RZ)) @ RY)))
            elif k == "cry":
                _, t, kk, c, tg = op
                RY = _ry(np.array(e[t, kk, 0]))
                ge[t, kk, 0] += 2 * np.real(np.vdot(lam, self._ctl(st, c, tg, -0.5j * (Y @ RY), True)))
            elif k == "crz":
                _, t, kk, c, tg = op
                RZ = _rz(np.array(e[t, kk, 1]))
                ge[t, kk, 1] += 2 * np.real(np.vdot(lam, self._ctl(st, c, tg, -0.5j * (Z @ RZ), True)))
            lam = self._apply(lam, op, g, l, e, dagger=True)
        return z, np.concatenate([gg.ravel(), gl.ravel(), ge.ravel()])

    def init(self, seed):
        r = np.random.default_rng(seed)
        return np.concatenate([1 + r.normal(0, .04, self.n_gamma), r.uniform(-.08, .08, self.n_local), r.uniform(-.08, .08, self.n_ent)])


def fit_params(circ, U, target, seed=42, maxiter=60, late_weight=3.0, delta=.12, temp=.06, train=True):
    """Cached wrapper: identical fits requested by different scripts are trained once (key: circuit, data, settings)."""
    import hashlib
    d = os.environ.get("RQNN_CACHE")
    if not d or not train:
        return _fit(circ, U, target, seed, maxiter, late_weight, delta, temp, train)
    h = hashlib.sha1()
    for v in (np.asarray(U, float), np.asarray(target, float)):
        h.update(np.ascontiguousarray(v).tobytes())
    h.update(repr((circ.n, circ.zz, circ.edges, circ.T, circ.entangle, seed, maxiter, late_weight, delta, temp)).encode())
    f = os.path.join(d, h.hexdigest() + ".npy")
    if os.path.exists(f):
        return np.load(f)
    p = _fit(circ, U, target, seed, maxiter, late_weight, delta, temp, train)
    os.makedirs(d, exist_ok=True); np.save(f + ".tmp.npy", p); os.replace(f + ".tmp.npy", f)
    return p


def _fit(circ, U, target, seed=42, maxiter=60, late_weight=3.0, delta=.12, temp=.06, train=True):
    """Same objective as rqnn_torch.fit_params: asymmetric pseudo-Huber on mean_q <Z_q> vs a tanh-scaled teacher,
    with the same weak priors; box constraints as bounds of L-BFGS-B (history 12)."""
    U = np.asarray(U, float); y = np.asarray(target, float)
    p0 = circ.init(seed)
    if not train:
        return p0
    lo = np.concatenate([np.zeros(circ.n_gamma), np.full(circ.n_local + circ.n_ent, -math.pi)])
    hi = np.concatenate([np.full(circ.n_gamma, 2.5), np.full(circ.n_local + circ.n_ent, math.pi)])
    B, n = U.shape[0], circ.n
    a, b = circ.n_gamma, circ.n_gamma + circ.n_local

    def f(p):
        box = {}

        def dz(zq):
            err = zq.mean(1) - y
            sg = 1 / (1 + np.exp(-err / temp))
            w = 1 + (late_weight - 1) * sg
            sq = np.sqrt(1 + (err / delta) ** 2)
            ph = delta ** 2 * (sq - 1)
            box["loss"] = (w * ph).mean()
            derr = ((late_weight - 1) * sg * (1 - sg) / temp * ph + w * err / sq) / B
            return np.repeat(derr[:, None] / n, n, 1)
        _, gr = circ.value_and_grad(p, U, dz)
        loss = box["loss"]
        G, L, E = p[:a], p[a:b], p[b:]
        loss += .002 * ((G - 1) ** 2).mean() + .0005 * (L ** 2).mean() + (.0005 * (E ** 2).mean() if E.size else 0.0)
        reg = np.concatenate([.004 * (G - 1) / G.size, .001 * L / L.size, (.001 * E / E.size) if E.size else E])
        return loss, gr + reg

    r = minimize(f, np.clip(p0, lo, hi), jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)),
                 options=dict(maxiter=maxiter, maxcor=12, gtol=1e-6, ftol=1e-10))
    return r.x
