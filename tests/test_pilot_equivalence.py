"""The package with the PILOT settings (d = 16, pilot KL order, no sign convention,
pilot seeds) does exactly what the frozen pilot code does (relative difference
<= 1e-10 on every output key except wall times).

Fast version: the pilot code runs in a temporary copy of pilot/ (pilot/ itself is
never touched), with a deterministic stand-in surrogate file and short chains.
The full Phase 1 numbers are checked by test_reproduce_phase1.py (slow).
"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from bracket_mcmc.bracket import Target
from bracket_mcmc.fe import Grid, Problem
from bracket_mcmc.kl import kl_basis
from bracket_mcmc.mcmc import pilot_experiment, synthetic_data
from bracket_mcmc.surrogate import PCANet, generate_dataset

from conftest import PILOT, compare_outputs


def pilot_problem(s=1.0):
    return Problem(Grid(64), kl_basis(64, 0.3, s, 16, order="pilot", sign_convention="none"))


def fake_net_arrays(P, seed=123):
    """Deterministic stand-in for net{SS}.npz: mean = FE solution at theta = 0, small random MLP."""
    rng = np.random.default_rng(seed)
    mu = P.solve_theta(np.zeros(P.d))
    return dict(mu=mu, B=1e-3 * rng.standard_normal((P.m * P.m, 60)), sc=np.array(1.0),
                W0=0.1 * rng.standard_normal((P.d, 384)), b0=0.1 * rng.standard_normal(384),
                W1=0.05 * rng.standard_normal((384, 384)), b1=0.1 * rng.standard_normal(384),
                W2=0.05 * rng.standard_normal((384, 60)), b2=0.1 * rng.standard_normal(60))


@pytest.fixture(scope="module")
def pilot_copy(tmp_path_factory):
    d = tmp_path_factory.mktemp("pilot_copy") / "bracket_mcmc_pilot"
    shutil.copytree(PILOT, d, ignore=shutil.ignore_patterns("results"))
    return d


def run_pilot(cwd, args, SS="1"):
    env = {**os.environ, "SS": SS, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    r = subprocess.run([sys.executable, *args], cwd=cwd, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


def test_dataset_matches_pilot(pilot_copy):
    """First 20 samples of pilot data.py (rng 0), solved by pilot common.py."""
    code = ("import numpy as np; from common import *; T=np.random.default_rng(0).standard_normal((6000,d))[:20]; "
            "U=np.empty((20,m*m),np.float32)\nfor i in range(20): U[i]=solve(weights(coef(T[i])),b.ravel())\n"
            "np.savez('ds.npz',T=T,U=U,K=K,cP2=cP2)")
    run_pilot(pilot_copy, ["-c", code])
    D = np.load(pilot_copy / "ds.npz")
    P = pilot_problem()
    T, U, _ = generate_dataset(P, 20, np.random.default_rng(0), "float32")
    assert np.array_equal(T, D["T"])
    assert np.array_equal(U, D["U"])
    assert np.array_equal(P.grid.K, D["K"])
    assert P.grid.cP2 == D["cP2"]


@pytest.mark.parametrize("case,SS,args", [("A", "1", ("0.05", "200", "0.08")),
                                          ("C", "2", ("0.05", "150", "0.05"))])
def test_experiment_matches_pilot_mc3(pilot_copy, case, SS, args):
    P = pilot_problem(float(SS))
    arrays = fake_net_arrays(P)
    np.savez(pilot_copy / f"net{SS}.npz", **arrays)
    lines = run_pilot(pilot_copy, ["mc3.py", *args], SS).strip().splitlines()
    old_chains, old_da = json.loads(lines[0]), json.loads(lines[1])
    noise, NS, beta = float(args[0]), int(args[1]), float(args[2])
    tt, y, sig = synthetic_data(P, noise, 7)
    T = Target(P, y, sig, PCANet.from_arrays(arrays, P.m))
    chains, da = pilot_experiment(T, tt, NS, beta, 1, meta=dict(SS=float(SS), noise=noise))
    chains, da = json.loads(json.dumps(chains)), json.loads(json.dumps(da))
    assert compare_outputs(old_chains, chains) == []
    assert compare_outputs(old_da, da) == []
