import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import math  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from bracket_mcmc.fe import Grid, Problem, weights  # noqa: E402
from bracket_mcmc.kl import kl_basis  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
PILOT = REPO / "pilot" / "bracket_mcmc_pilot"


@pytest.fixture(scope="session")
def grid():
    return Grid(64)


@pytest.fixture(scope="session")
def problem(grid):
    """Phase 2 default: d = 17, sorted order, sign convention, s = 1."""
    return Problem(grid, kl_basis(64, 0.3, 1.0, 17))


@pytest.fixture(scope="session")
def problem_hc(grid):
    """High contrast (s = 2), d = 17."""
    return Problem(grid, kl_basis(64, 0.3, 2.0, 17))


class PerturbedSolution:
    """Stand-in surrogate: the FE solution at a shifted theta (relative error of a few %)."""

    def __init__(self, problem, shift=0.15, seed=11):
        self.P = problem
        self.dt = shift * np.random.default_rng(seed).standard_normal(problem.d)

    def __call__(self, t):
        return self.P.solve_theta(t + self.dt).reshape(self.P.m, self.P.m)


def flatten(x, prefix=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flatten(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from flatten(v, f"{prefix}[{i}]")
    else:
        yield prefix, x


def compare_outputs(old: dict, new: dict, rtol=1e-10, skip=(".ms", "ms")):
    """Key-by-key comparison; returns a list of mismatch strings (empty = all match)."""
    o, n = dict(flatten(old)), dict(flatten(new))
    bad = []
    for k in sorted(set(o) | set(n)):
        if any(k == s or k.endswith(s) for s in skip):
            continue
        if k not in o or k not in n:
            bad.append(f"{k}: missing ({'old' if k not in o else 'new'})")
            continue
        a, b = o[k], n[k]
        if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or \
                not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            if a != b:
                bad.append(f"{k}: {a!r} != {b!r}")
            continue
        r = abs(a - b) / abs(a) if a != 0 else abs(a - b)
        if not (r <= rtol) or math.isnan(r):
            bad.append(f"{k}: old {a!r} new {b!r} rel {r:.3e}")
    return bad
