"""The Gauss-Radau bound is never below the true energy error (observed numerically).

Checked at every PCG iterate whose true energy error is >= 1e-6 ||u||_A; below that
the reference error itself is rounding noise. No slack: bound >= true error.
"""
import numpy as np
import pytest

from bracket_mcmc.bounds import PCG, energy_norm
from bracket_mcmc.fe import weights

from conftest import PerturbedSolution


def _check(problem, thetas, warm):
    m = problem.m
    net = PerturbedSolution(problem) if warm else None
    checked = 0
    for t in thetas:
        a = problem.coef(t)
        w = weights(a)
        u = problem.solve(w, problem.grid.b.ravel()).reshape(m, m)
        un = energy_norm(problem, w, u)
        x0 = net(t) if warm else np.zeros((m, m))
        c = PCG(problem, w, a.min(), problem.grid.b, x0)
        for _ in range(40):
            true = energy_norm(problem, w, u - c.x)
            if true < 1e-6 * un:
                break
            bound = np.sqrt(max(c.eta2(), 0))
            assert bound >= true, (bound, true, c.k)
            checked += 1
            c.step()
    return checked


@pytest.mark.parametrize("warm", [False, True])
def test_bound_never_below_true_error(problem, warm):
    thetas = np.random.default_rng(101).standard_normal((150, problem.d))
    assert _check(problem, thetas, warm) > 1000


@pytest.mark.parametrize("warm", [False, True])
def test_bound_never_below_true_error_high_contrast(problem_hc, warm):
    thetas = np.random.default_rng(202).standard_normal((60, problem_hc.d))
    assert _check(problem_hc, thetas, warm) > 1000
