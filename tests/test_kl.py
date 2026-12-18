"""KL basis: deterministic order, sign convention, hash stability, pilot order."""
import json
import subprocess
import sys

import numpy as np
import pytest

from bracket_mcmc import kl
from bracket_mcmc.io import HashMismatch, load_checked, save_checked

from conftest import PILOT


def test_hash_identical_twice_in_process():
    a, b = kl.kl_basis(d=17), kl.kl_basis(d=17)
    assert np.array_equal(a.M, b.M)
    assert a.sha256 == b.sha256


def test_hash_identical_across_two_processes():
    code = "from bracket_mcmc.kl import kl_basis; print(kl_basis(d=17).sha256)"
    out = [subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
           for _ in range(2)]
    assert out[0] == out[1] == kl.kl_basis(d=17).sha256


@pytest.mark.parametrize("seed", range(5))
def test_shuffled_input_gives_same_basis(seed):
    w, V = kl.eig_1d(64, 0.3)
    perm = np.random.default_rng(seed).permutation(64)
    ref = kl.kl_basis(d=17)
    got = kl.kl_basis(d=17, eig1d=(w[perm], V[:, perm]))
    assert got.modes == ref.modes
    assert np.array_equal(got.M, ref.M)
    assert got.sha256 == ref.sha256


def test_tie_break_rule_d17():
    b = kl.kl_basis(d=17)
    assert b.modes[-2:] == [(0, 5), (5, 0)]            # equal eigenvalues: (i, j) lexicographic
    assert b.modes[1:3] == [(0, 1), (1, 0)]
    assert abs(b.explained - 0.7098575873402261) < 1e-15


def test_cut_inside_tie_group_is_refused():
    with pytest.raises(ValueError, match="splits a group"):
        kl.kl_basis(d=16)


def test_sign_convention_largest_abs_entry_positive():
    _, V = kl.eig_1d(64, 0.3)
    for k in range(V.shape[1]):
        a = np.abs(V[:, k])
        i = np.flatnonzero(a >= a.max() * (1 - kl.SIGN_RTOL))[0]
        assert V[i, k] > 0
    # the rule is idempotent and undoes any sign flip
    flips = np.where(np.random.default_rng(0).random(64) < .5, -1.0, 1.0)
    assert np.array_equal(kl.sign_fix(V * flips), V)


def test_pilot_order_reproduces_pilot_basis_bitwise(tmp_path):
    code = ("import sys, json; sys.path.insert(0, sys.argv[1]); import common, numpy as np; "
            "np.save(sys.argv[2], common.M); print(json.dumps(float(common.expl)))")
    out = tmp_path / "pilot_M.npy"
    r = subprocess.run([sys.executable, "-c", code, str(PILOT), str(out)], capture_output=True, text=True,
                       check=True, env={**__import__("os").environ, "SS": "1"})
    M_pilot = np.load(out)
    b = kl.kl_basis(64, 0.3, 1.0, 16, order="pilot", sign_convention="none")
    assert np.array_equal(b.M, M_pilot)
    assert b.explained == json.loads(r.stdout)


def test_hash_checked_on_load(tmp_path):
    a = kl.kl_basis(d=17)
    other = kl.kl_basis(64, 0.3, 1.0, 16, order="pilot", sign_convention="none")
    p = save_checked(tmp_path / "x.npz", a.sha256, T=np.zeros(3))
    assert np.array_equal(load_checked(p, a.sha256)["T"], np.zeros(3))
    with pytest.raises(HashMismatch):
        load_checked(p, other.sha256)
    with pytest.raises(FileExistsError):
        save_checked(p, a.sha256, T=np.ones(3))
