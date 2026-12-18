"""Bracketed chains make the same accept/reject decisions as the FE chain
for the same random numbers (observed numerically)."""
import numpy as np
import pytest

from bracket_mcmc.bracket import Target
from bracket_mcmc.mcmc import dag, run_chain, synthetic_data

from conftest import PerturbedSolution


def _setup(problem, noise=0.05):
    tt, y, sig = synthetic_data(problem, noise, 7)
    return tt, Target(problem, y, sig, PerturbedSolution(problem))


@pytest.mark.parametrize("noise,beta", [(0.05, 0.08), (0.01, 0.02)])
def test_bracketed_chain_same_decisions_as_fe_chain(problem, noise, beta):
    tt, T = _setup(problem, noise)
    NS, seed = 300, 1
    F = run_chain(T, tt, "full", NS, beta, seed)
    assert 0 < F["acc"] < 1
    for mode in ("P_w", "P_c", "PD_w"):
        g = run_chain(T, tt, mode, NS, beta, seed)
        assert g["viol"] == 0, f"{mode}: stalled refinements"
        assert np.array_equal(g["dec"], F["dec"]), mode
        assert np.array_equal(g["chain"], F["chain"]), mode


def test_bracketed_chain_same_decisions_high_contrast(problem_hc):
    tt, T = _setup(problem_hc)
    F = run_chain(T, tt, "full", 150, 0.05, 3)
    g = run_chain(T, tt, "P_w", 150, 0.05, 3)
    assert g["viol"] == 0
    assert np.array_equal(g["dec"], F["dec"])


def test_bracketed_delayed_acceptance_same_decisions_as_exact(problem):
    tt, T = _setup(problem)
    a, pa, _, _ = dag(T, tt, 300, 0.08, 1, exact=True)
    g, pg, it, per = dag(T, tt, 300, 0.08, 1, exact=False)
    assert pa == pg > 0
    assert np.array_equal(a, g)
    assert per.sum() / 300 == it


def test_different_seeds_give_different_chains(problem):
    tt, T = _setup(problem)
    a = run_chain(T, tt, "full", 50, 0.08, 1)
    b = run_chain(T, tt, "full", 50, 0.08, 2)
    assert not np.array_equal(a["chain"], b["chain"])


def test_stall_behaviour_unchanged_until_phase3(problem):
    """Phase 2 keeps the pilot's stall rule: after max_refine refinements the step is
    rejected and counted (viol). This documents current behaviour; it is NOT exact."""
    tt, T = _setup(problem)
    g = run_chain(T, tt, "P_c", 30, 0.08, 1, max_refine=0)
    assert g["viol"] > 0
    assert g["acc"] == 0.0
    with pytest.raises(RuntimeError):
        dag(T, tt, 300, 0.08, 1, exact=False, max_refine=0)


@pytest.mark.skip(reason="Phase 3: stalled refinements must fall back to a direct FE solve "
                         "(required by the project instructions; not implemented in Phase 2)")
def test_stalled_refinement_falls_back_to_direct_fe_solve():
    pass
