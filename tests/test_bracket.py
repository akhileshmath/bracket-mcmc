"""The bracket [lo, hi] contains the true FE misfit (observed numerically).

Checked at every refinement while hi - lo > 1e-8 max(1, Phi); no slack.
"""
import numpy as np
import pytest

from bracket_mcmc.bracket import PD, Primal, Target
from bracket_mcmc.mcmc import synthetic_data

from conftest import PerturbedSolution


def _target(problem, noise, seed):
    tt, y, sig = synthetic_data(problem, noise, seed)
    return tt, Target(problem, y, sig, PerturbedSolution(problem))


@pytest.mark.parametrize("cls", [Primal, PD])
@pytest.mark.parametrize("warm", [True, False])
@pytest.mark.parametrize("noise", [0.05, 0.01])
def test_bracket_contains_fe_misfit(problem, cls, warm, noise):
    tt, T = _target(problem, noise, 7)
    rng = np.random.default_rng(303)
    checked = 0
    for j in range(40):
        t = tt + 0.3 * rng.standard_normal(problem.d) if j % 2 else rng.standard_normal(problem.d)
        phi = T.phi(t)
        z = cls(T, t, warm)
        for _ in range(60):
            if z.hi - z.lo <= 1e-8 * max(1.0, phi):
                break
            assert z.lo <= phi <= z.hi, (z.lo, phi, z.hi, z.c.k)
            checked += 1
            z.refine()
    assert checked > 200


def test_bracket_contains_fe_misfit_high_contrast(problem_hc):
    tt, T = _target(problem_hc, 0.05, 7)
    rng = np.random.default_rng(404)
    for _ in range(25):
        t = tt + 0.3 * rng.standard_normal(problem_hc.d)
        phi = T.phi(t)
        for cls in (Primal, PD):
            z = cls(T, t, True)
            for _ in range(120):
                if z.hi - z.lo <= 1e-8 * max(1.0, phi):
                    break
                assert z.lo <= phi <= z.hi
                z.refine()
