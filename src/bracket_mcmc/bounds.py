"""A posteriori energy-error bound by preconditioned CG with the Gauss-Radau formula.

PCG on A(theta) x = b, preconditioned by the fixed a = 1 Laplacian L (applied by
the sine transform). With mu = a_min(theta) a lower bound for the spectrum of
L^{-1} A(theta), the Gauss-Radau quantity eta^2 = g * (r, z) is an upper bound for
the squared energy error ||u - x_k||_A^2, in exact arithmetic (proved in exact
arithmetic; in floating point it is observed numerically, see tests).

The update is the pilot's (mc.py class PCG), operation by operation.
"""
from __future__ import annotations

import numpy as np


class Counter:
    """Counts PCG iterations (replaces the pilot's global ``its``)."""

    def __init__(self):
        self.its = 0


class PCG:
    """Warm-started PCG with the Gauss-Radau upper bound, mu = a_min."""

    def __init__(self, problem, w, amin: float, rhs: np.ndarray, x0: np.ndarray, counter: Counter | None = None):
        self.P = problem
        self.w = w
        self.am = amin
        self.counter = counter if counter is not None else Counter()
        self.x = x0.copy()
        self.r = rhs - problem.amul(w, x0)
        self.z = problem.grid.Pinv(self.r)
        self.rz = (self.r * self.z).sum()
        self.p = self.z.copy()
        self.g = 1 / amin
        self.k = 0

    def eta2(self) -> float:
        """Gauss-Radau upper bound for the squared energy error of the current iterate."""
        return self.g * self.rz

    def step(self) -> None:
        self.counter.its += 1
        self.k += 1
        if self.rz < 1e-28:
            return
        Ap = self.P.amul(self.w, self.p)
        al = self.rz / (self.p * Ap).sum()
        self.x += al * self.p
        self.r -= al * Ap
        self.z = self.P.grid.Pinv(self.r)
        n2 = (self.r * self.z).sum()
        de = n2 / self.rz
        self.g = (self.g - al) / (self.am * (self.g - al) + de)
        self.rz = n2
        self.p = self.z + de * self.p


def energy_norm(problem, w, e: np.ndarray) -> float:
    """||e||_A for e of shape (m, m)."""
    return np.sqrt(max((e * problem.amul(w, e)).sum(), 0))
