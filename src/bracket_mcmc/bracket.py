"""Computable brackets for the misfit Phi(theta) = 1/2 |(y - K u(theta)) / sigma|^2.

Primal bracket. With r = |(y - K x)/sigma| for the PCG iterate x and
eps = cP / sqrt(a_min) * eta >= |(K (u - x))/sigma| (eta = Gauss-Radau bound):

    0.5 * max(r - eps, 0)^2 <= Phi <= 0.5 * (r + eps)^2.

The adjoint variant (PD) intersects this with a linearised bracket.
Arithmetic follows the pilot (mc.py classes Primal and PD) operation by operation.
"""
from __future__ import annotations

import numpy as np

from .bounds import PCG, Counter
from .fe import weights


class Target:
    """Data, noise level, surrogate and output constant for one inverse problem."""

    def __init__(self, problem, y: np.ndarray, sig: float, net=None):
        self.P = problem
        self.y = y
        self.sig = sig
        self.net = net                      # callable theta -> (m, m) starting guess, or None
        self.cP = np.sqrt(problem.grid.cP2) / sig

    def phi(self, t) -> float:
        """FE misfit (one direct FE solve)."""
        u = self.P.solve(weights(self.P.coef(t)), self.P.grid.b.ravel())
        r = (self.y - self.P.grid.K @ u) / self.sig
        return .5 * r @ r

    def phi_surrogate(self, t) -> float:
        return .5 * np.sum(((self.y - self.P.grid.K @ self.net(t).ravel()) / self.sig) ** 2)


class Primal:
    """Bracket from the energy bound only."""

    def __init__(self, target: Target, t, warm: bool = True, counter: Counter | None = None):
        P = target.P
        self.T = target
        a = P.coef(t)
        self.w = weights(a)
        self.am = a.min()
        x0 = target.net(t) if warm else np.zeros((P.m, P.m))
        self.c = PCG(P, self.w, self.am, P.grid.b, x0, counter)
        self.C = target.cP / np.sqrt(self.am)
        self.br()

    def br(self):
        T = self.T
        self.rr = np.linalg.norm(T.y - T.P.grid.K @ self.c.x.ravel()) / T.sig
        self.eps = self.C * np.sqrt(max(self.c.eta2(), 0))
        self.lo = .5 * max(self.rr - self.eps, 0) ** 2
        self.hi = .5 * (self.rr + self.eps) ** 2

    def refine(self):
        self.c.step()
        self.br()

    @property
    def width(self):
        return self.hi - self.lo


class PD(Primal):
    """One adjoint for the linearised misfit: width = eta_u * eta_z + eps^2 / 2."""

    def __init__(self, target: Target, t, warm: bool = True, counter: Counter | None = None):
        self.a = None
        self._counter = counter
        super().__init__(target, t, warm, counter)

    def br(self):
        super().br()
        T = self.T
        P = T.P
        K, y, sig = P.grid.K, T.y, T.sig
        m = P.m
        if self.a is None and self.eps < 3 * max(self.rr, 1):
            # start the adjoint once the primal is decent; goal frozen at the current iterate
            self.x0 = self.c.x.copy()
            self.res0 = (y - K @ self.x0.ravel()) / sig
            self.gl = -(K.T @ self.res0).reshape(m, m) / sig
            self.a = PCG(P, self.w, self.am, self.gl, np.zeros((m, m)), self.c.counter)
        if self.a is not None:
            # Phi(u) = 1/2|res0|^2 + l(u - x0) + 1/2|K(u - x0)/sig|^2, v = current iterate
            v = self.c.x
            dv = K @ (v - self.x0).ravel() / sig
            lin = (self.a.x * self.c.r).sum()
            w1 = np.sqrt(max(self.a.eta2() * self.c.eta2(), 0))
            q = np.linalg.norm(dv)
            base = .5 * (self.res0 @ self.res0) + (self.gl * (v - self.x0)).sum() + lin
            lo = base - w1 + .5 * max(q - self.eps, 0) ** 2
            hi = base + w1 + .5 * (q + self.eps) ** 2
            self.lo = max(self.lo, lo)
            self.hi = min(self.hi, hi)

    def refine(self):
        self.c.step()
        if self.a is not None:
            self.a.step()
        self.br()
