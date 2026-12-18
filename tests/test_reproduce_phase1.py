"""SLOW (about 25 min): the package with the pilot settings reproduces the Phase 1
scratch numbers saved in results/reproduction/ to a relative difference of 1e-10
(every key except wall times): data.py output, surrogate errors and losses, and
the full mc3.py output for cases A, B and C.

Run with: pytest -m slow
"""
import json

import numpy as np
import pytest

from bracket_mcmc.bracket import Target
from bracket_mcmc.fe import problem_from_config
from bracket_mcmc.io import load_config, seeds
from bracket_mcmc.mcmc import pilot_experiment, synthetic_data
from bracket_mcmc.surrogate import generate_dataset, relative_errors, train_pcanet

from conftest import REPO, compare_outputs

pytestmark = pytest.mark.slow

REF = {"A": "caseA_2026-12-18_r2.json", "B": "caseB_2026-12-18.json", "C": "caseC_2026-12-18.json"}
_cache = {}


def surrogate_for(cfg):
    """Data + PCA-Net for a pilot config (cached per SS: cases A and B share them)."""
    key = cfg["kl"]["s"]
    if key not in _cache:
        P = problem_from_config(cfg)
        S = seeds(cfg)
        T, U, data_info = generate_dataset(P, int(cfg["data"]["N"]), np.random.default_rng(S["data"]),
                                           cfg["data"]["dtype"])
        sc = cfg["surrogate"]
        net, info = train_pcanet(P, T, U, Ntr=sc["Ntr"], r=sc["r"], hidden=tuple(sc["hidden"]), lrs=tuple(sc["lrs"]),
                                 epochs_per_stage=sc["epochs_per_stage"], batch_size=sc["batch_size"],
                                 alpha=sc["alpha"], random_state=S["train"], sign_convention=sc["sign_convention"],
                                 log=lambda *a: None)
        info["test"] = relative_errors(P, net, T, U, range(sc["Ntr"], sc["Ntr"] + sc["n_test"]))
        _cache[key] = (P, net, data_info, info)
    return _cache[key]


@pytest.mark.parametrize("case", ["A", "B", "C"])
def test_reproduce_phase1(case):
    ref = json.loads((REPO / "results" / "reproduction" / REF[case]).read_text())
    cfg = load_config(REPO / "configs" / f"pilot_case{case}.yaml")
    P, net, data_info, info = surrogate_for(cfg)

    old_data = {k: v for k, v in ref["data_py_output"].items() if k != "s_per_solve"}
    new_data = {k: data_info[k] for k in old_data}
    assert compare_outputs(old_data, new_data) == []

    rs = ref["surrogate"]
    old_s = dict(POD_energy_lost=rs["POD_energy_lost"], final_train_loss=rs["final_train_loss"],
                 losses=[s["loss"] for s in rs["loss_per_stage"]],
                 med=rs["test_rel_energy_err_median"], q95=rs["test_rel_energy_err_q95"],
                 omed=rs["test_rel_obs_err_median"], oq95=rs["test_rel_obs_err_q95"])
    new_s = dict(POD_energy_lost=info["POD_energy_lost"], final_train_loss=info["final_train_loss"],
                 losses=[s["loss"] for s in info["loss_per_stage"]],
                 med=info["test"]["rel_energy_err_median"], q95=info["test"]["rel_energy_err_q95"],
                 omed=info["test"]["rel_obs_err_median"], oq95=info["test"]["rel_obs_err_q95"])
    assert compare_outputs(old_s, new_s) == []

    mc = cfg["mcmc"]
    S = seeds(cfg)
    tt, y, sig = synthetic_data(P, float(mc["noise"]), S["truth"])
    chains, da = pilot_experiment(Target(P, y, sig, net), tt, int(mc["NS"]), float(mc["beta"]), S["proposals"],
                                  meta=dict(SS=float(cfg["kl"]["s"]), noise=float(mc["noise"])))
    chains, da = json.loads(json.dumps(chains)), json.loads(json.dumps(da))
    assert compare_outputs(ref["comparison"]["chains"]["new_output"], chains) == []
    assert compare_outputs(ref["comparison"]["delayed_acceptance"]["new_output"], da) == []
