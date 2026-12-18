"""Run the pilot's experiment (FE, surrogate, bracketed chains, delayed acceptance) from a config.

Usage: python scripts/run_experiment.py configs/<name>.yaml [--NS N]
Reads cfg.surrogate.path (KL hash checked). Writes a result JSON in results/experiments/.
"""
import _threads  # noqa: F401
import argparse
import time

from bracket_mcmc.bracket import Target
from bracket_mcmc.fe import problem_from_config
from bracket_mcmc.io import load_checked, load_config, seeds, write_result
from bracket_mcmc.mcmc import pilot_experiment, synthetic_data
from bracket_mcmc.surrogate import PCANet

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--NS", type=int, default=None, help="override chain length (for quick checks)")
a = ap.parse_args()
t0 = time.time()
cfg = load_config(a.config)
if a.NS:
    cfg["mcmc"]["NS"] = a.NS
P = problem_from_config(cfg)
net = PCANet.from_arrays(load_checked(cfg["surrogate"]["path"], P.basis.sha256), P.m)
mc = cfg["mcmc"]
S = seeds(cfg)
tt, y, sig = synthetic_data(P, float(mc["noise"]), S["truth"])
target = Target(P, y, sig, net)
chains, da = pilot_experiment(target, tt, int(mc["NS"]), float(mc["beta"]), S["proposals"],
                              meta=dict(SS=float(cfg["kl"]["s"]), noise=float(mc["noise"])),
                              max_refine=int(mc["max_refine"]))
print(chains)
print(da)
print("wrote", write_result("results/experiments", cfg["name"], cfg,
                            dict(chains=chains, delayed_acceptance=da), t0,
                            extra=dict(kl_sha256=P.basis.sha256, kl_modes=P.basis.modes)))
