"""Finite element model: -div(a grad u) = 1 on the unit square, u = 0 on the boundary.

P1 elements on right triangles with a cellwise-constant coefficient give the
5-point stencil; each edge weight is the mean of the two adjacent cell values.
Unknowns are the m x m interior nodes (m = n - 1), row-major. All arrays float64.

The arithmetic follows the frozen pilot (pilot/bracket_mcmc_pilot/common.py)
operation by operation, so that pilot settings reproduce pilot numbers exactly.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solveh_banded


class Grid:
    """Uniform n x n grid, sine-transform preconditioner (a = 1 Laplacian) and observations."""

    def __init__(self, n: int = 64, obs_centres=(0.15, 0.85, 5), obs_half_width: float = 0.05):
        self.n = n
        self.m = m = n - 1
        self.h = h = 1 / n
        j = np.arange(1, m + 1)
        self.S = np.sqrt(2 / n) * np.sin(np.pi * np.outer(j, j) / n)
        lam = 2 - 2 * np.cos(np.pi * j / n)
        self.iL = 1 / (lam[:, None] + lam[None])
        self.b = np.full((m, m), h * h)
        self.K = local_average_operator(n, *obs_centres, obs_half_width)
        PK = np.stack([self.Pinv(k.reshape(m, m)).ravel() for k in self.K])
        # largest eigenvalue of K L^{-1} K^T (L = a = 1 stencil): output constant cP^2
        self.cP2 = np.linalg.eigvalsh(self.K @ PK.T)[-1]

    def Pinv(self, r: np.ndarray) -> np.ndarray:
        """Apply L^{-1} (a = 1 five-point matrix) by the discrete sine transform."""
        S = self.S
        return S @ ((S @ r @ S) * self.iL) @ S


def local_average_operator(n: int, lo: float = 0.15, hi: float = 0.85, k: int = 5,
                           half_width: float = 0.05) -> np.ndarray:
    """Rows = averages of interior nodal values over square patches (k x k centres in [lo, hi]^2).

    Data are local averages only, never point values.
    """
    m = n - 1
    h = 1 / n
    xs = np.arange(1, m + 1) * h
    K = []
    for cx in np.linspace(lo, hi, k):
        for cy in np.linspace(lo, hi, k):
            v = np.outer(np.abs(xs - cx) <= half_width + 1e-12,
                         np.abs(xs - cy) <= half_width + 1e-12).astype(float)
            K.append((v / v.sum()).ravel())
    return np.array(K)


def coefficient(M: np.ndarray, theta: np.ndarray, n: int) -> np.ndarray:
    """Cell values a = exp(M theta), shape (n, n)."""
    return np.exp(M @ theta).reshape(n, n)


def weights(a: np.ndarray):
    """Edge weights: mean of the two adjacent cells. wx (n, m), wy (m, n)."""
    wx = .5 * (a[:, :-1] + a[:, 1:])
    wy = .5 * (a[:-1, :] + a[1:, :])
    return wx, wy


def a_min(a: np.ndarray) -> float:
    """Smallest cell value; every edge weight is >= a_min, so A >= a_min * L (Loewner order)."""
    return a.min()


def amul(w, u: np.ndarray, n: int) -> np.ndarray:
    """Apply the stiffness matrix A(a) to interior values u (m x m)."""
    wx, wy = w
    U = np.zeros((n + 1, n + 1))
    U[1:-1, 1:-1] = u
    fx = wx * (U[1:, 1:-1] - U[:-1, 1:-1])
    fy = wy * (U[1:-1, 1:] - U[1:-1, :-1])
    return -(fx[1:] - fx[:-1]) - (fy[:, 1:] - fy[:, :-1])


def solve(w, B: np.ndarray, m: int) -> np.ndarray:
    """Direct banded Cholesky solve A u = B (B of shape (m*m,) or (m*m, k), row-major).

    This is the finite element solve. It is not cheap.
    """
    wx, wy = w
    D = (wx[1:] + wx[:-1] + wy[:, 1:] + wy[:, :-1]).ravel()
    ab = np.zeros((m + 1, m * m))
    ab[0] = D
    e = -wy[:, 1:].copy()
    e[:, -1] = 0
    ab[1] = e.ravel()
    ab[m, :m * (m - 1)] = -wx[1:-1].ravel()
    return solveh_banded(ab, B, lower=True, check_finite=False)


class Problem:
    """Grid + KL basis: everything needed to map theta to the FE solution and observations."""

    def __init__(self, grid: Grid, basis):
        self.grid = grid
        self.basis = basis
        self.M = basis.M
        self.d = basis.M.shape[1]
        if basis.M.shape[0] != grid.n * grid.n:
            raise ValueError("KL basis does not match the grid")

    @property
    def n(self):
        return self.grid.n

    @property
    def m(self):
        return self.grid.m

    def coef(self, theta):
        return coefficient(self.M, theta, self.grid.n)

    def amul(self, w, u):
        return amul(w, u, self.grid.n)

    def solve(self, w, B):
        return solve(w, B, self.grid.m)

    def solve_theta(self, theta):
        """FE solution for theta, flattened (m*m,)."""
        return self.solve(weights(self.coef(theta)), self.grid.b.ravel())

    def observe(self, u_flat):
        return self.grid.K @ u_flat


def problem_from_config(cfg: dict) -> Problem:
    """Grid + KL basis from the ``grid``, ``kl`` and ``obs`` sections of a config."""
    from .kl import kl_basis
    n = int(cfg["grid"]["n"])
    k = cfg["kl"]
    o = cfg.get("obs", {})
    grid = Grid(n, (float(o.get("centre_lo", 0.15)), float(o.get("centre_hi", 0.85)), int(o.get("per_axis", 5))),
                float(o.get("half_width", 0.05)))
    basis = kl_basis(n, float(k["ell"]), float(k["s"]), int(k["d"]), k["order"], k["sign_convention"])
    return Problem(grid, basis)
