"""Truncated Karhunen-Loeve (KL) basis for the log-coefficient on the unit square.

The covariance is separable: exp(-|x - x'| / ell) in each direction, on the cell
centres of an n x n grid. The 2D eigenpairs are products of the 1D eigenpairs:
lambda_(i,j) = w_i * w_j, phi_(i,j) = v_i (x) v_j. Pairs (i,j) and (j,i) have
exactly equal eigenvalues, so the order of modes needs an explicit rule.

Two orders are available:

* ``"sorted"`` (default for new runs): eigenvalue descending; inside a group of
  equal eigenvalues (relative gap <= TIE_RTOL), (i, j) lexicographic. The cut d
  must not split a group; otherwise a ValueError is raised.
* ``"pilot"``: exactly the frozen pilot (``np.argsort(-L.ravel())``, not stable,
  no sign convention). Used only to reproduce the pilot.

Sign convention (``"largest_abs_positive"``): after every eigh, each eigenvector
is multiplied by +-1 so that its entry of largest absolute value is positive.
Entries within a relative SIGN_RTOL of the maximum count as tied (symmetric and
antisymmetric vectors have mirrored maxima that differ only by rounding); among
tied entries the one with the lowest index is made positive.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

TIE_RTOL = 1e-8
SIGN_RTOL = 1e-8
ORDERS = ("sorted", "pilot")
SIGN_CONVENTIONS = ("largest_abs_positive", "none")


def sign_fix(V: np.ndarray) -> np.ndarray:
    """Return a copy of V whose columns follow the largest-|entry|-positive rule."""
    V = np.array(V, dtype=np.float64, copy=True)
    for k in range(V.shape[1]):
        a = np.abs(V[:, k])
        i = int(np.flatnonzero(a >= a.max() * (1 - SIGN_RTOL))[0])
        if V[i, k] < 0:
            V[:, k] = -V[:, k]
    return V


def covariance_1d(n: int, ell: float) -> np.ndarray:
    """1D exponential covariance on n cell centres, times the cell width h (pilot)."""
    h = 1 / n
    x = (np.arange(n) + .5) / n
    return np.exp(-np.abs(x[:, None] - x[None]) / ell) * h


def eig_1d(n: int, ell: float, sign_convention: str = "largest_abs_positive"):
    """1D eigenvalues (descending) and L2-normalised eigenfunction values V (n x n)."""
    if sign_convention not in SIGN_CONVENTIONS:
        raise ValueError(f"unknown sign_convention {sign_convention!r}")
    h = 1 / n
    w, V = np.linalg.eigh(covariance_1d(n, ell))
    w = w[::-1]
    V = V[:, ::-1] / np.sqrt(h)
    if sign_convention == "largest_abs_positive":
        V = sign_fix(V)
    return w, V


def tie_groups(values_desc: np.ndarray, rtol: float = TIE_RTOL) -> list[list[int]]:
    """Group positions of a descending array; a new group starts at a relative gap > rtol."""
    groups, cur = [], [0]
    for k in range(1, len(values_desc)):
        if (values_desc[k - 1] - values_desc[k]) / values_desc[k - 1] > rtol:
            groups.append(cur)
            cur = [k]
        else:
            cur.append(k)
    groups.append(cur)
    return groups


def eigenvalue_table(w: np.ndarray, rtol: float = TIE_RTOL):
    """All 2D eigenvalue groups: value, multiplicity, cumulative count, modes, gap to next."""
    n = len(w)
    L = np.outer(w, w).ravel()
    o = np.argsort(-L, kind="stable")
    Ls = L[o]
    rows, cum = [], 0
    for g in tie_groups(Ls, rtol):
        cum += len(g)
        last = g[-1]
        gap = float((Ls[last] - Ls[last + 1]) / Ls[last]) if last + 1 < len(Ls) else None
        rows.append(dict(eigenvalue=float(Ls[g[0]]), multiplicity=len(g), cumulative=cum,
                         modes=sorted([int(o[k] // n), int(o[k] % n)] for k in g),
                         rel_gap_to_next=gap))
    return rows


def select_modes(w: np.ndarray, d: int, order: str = "sorted") -> list[tuple[int, int]]:
    """Choose d modes (i, j) from 1D eigenvalues w.

    For ``"sorted"``, w may be in any order: modes refer to positions in w, and the
    rule uses only eigenvalues and indices into the descending order of w.
    """
    w = np.asarray(w, dtype=np.float64)
    n = len(w)
    if order == "pilot":
        L = np.outer(w, w)
        idx = np.argsort(-L.ravel())[:d]
        return [(int(k // n), int(k % n)) for k in idx]
    if order != "sorted":
        raise ValueError(f"unknown order {order!r}")
    rank = np.argsort(-w, kind="stable")          # rank[r] = position of the r-th largest
    if np.any(np.diff(w[rank]) == 0):
        raise ValueError("1D eigenvalues are not distinct; the order rule is not defined")
    ws = w[rank]
    L = np.outer(ws, ws).ravel()
    o = np.argsort(-L, kind="stable")
    Ls = L[o]
    chosen, count = [], 0
    for g in tie_groups(Ls):
        if count >= d:
            break
        if count + len(g) > d:
            raise ValueError(f"d = {d} splits a group of {len(g)} equal eigenvalues "
                             f"(positions {count + 1}..{count + len(g)}); choose another d")
        chosen += sorted((int(o[k] // n), int(o[k] % n)) for k in g)
        count += len(g)
    return [(int(rank[i]), int(rank[j])) for i, j in chosen]


@dataclass
class KLBasis:
    M: np.ndarray                      # (n*n, d): log a = M @ theta, row-major cells
    eigenvalues: np.ndarray            # (d,)
    modes: list                        # [(i, j)] in theta order (indices of 1D modes, descending)
    explained: float                   # sum of chosen eigenvalues (total is 1 for this kernel)
    meta: dict = field(default_factory=dict)

    @property
    def sha256(self) -> str:
        return basis_hash(self.M, self.meta)


def basis_hash(M: np.ndarray, meta: dict) -> str:
    """SHA-256 over the metadata (sorted JSON) and the bytes of M (C order, little-endian f8)."""
    h = hashlib.sha256()
    h.update(json.dumps(meta, sort_keys=True).encode())
    a = np.ascontiguousarray(M, dtype="<f8")
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def kl_basis(n: int = 64, ell: float = 0.3, s: float = 1.0, d: int = 17,
             order: str = "sorted", sign_convention: str = "largest_abs_positive",
             eig1d=None) -> KLBasis:
    """Build the truncated KL basis. ``eig1d`` = (w, V) may be given (in any column order)."""
    if order not in ORDERS:
        raise ValueError(f"unknown order {order!r}")
    h = 1 / n
    if eig1d is None:
        w, V = eig_1d(n, ell, sign_convention)
    else:
        w, V = (np.asarray(a, dtype=np.float64) for a in eig1d)
    modes = select_modes(w, d, order)
    if order == "pilot":
        # exact pilot arithmetic (common.kl): sqrt(L[k]) * outer(V[:, i], V[:, j])
        L = np.outer(w, w)
        idx = [i * n + j for i, j in modes]
        M = np.stack([np.sqrt(L.ravel()[k]) * np.outer(V[:, k // n], V[:, k % n]).ravel() for k in idx], 1)
        expl = L.ravel()[idx].sum()
        lam = L.ravel()[idx]
    else:
        lam = np.array([w[i] * w[j] for i, j in modes])
        M = np.stack([np.sqrt(l) * np.outer(V[:, i], V[:, j]).ravel() for l, (i, j) in zip(lam, modes)], 1)
        expl = lam.sum()
        # report modes as ranks of the 1D eigenvalues, independent of the input column order
        rank_of = np.empty(n, dtype=int)
        rank_of[np.argsort(-w, kind="stable")] = np.arange(n)
        modes = [(int(rank_of[i]), int(rank_of[j])) for i, j in modes]
    meta = dict(n=int(n), ell=float(ell), s=float(s), d=int(d), order=order,
                sign_convention=sign_convention, h=float(h))
    return KLBasis(M=s * M, eigenvalues=np.asarray(lam, dtype=np.float64), modes=modes,
                   explained=float(expl), meta=meta)
