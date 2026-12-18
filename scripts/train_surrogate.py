"""Train the PCA-Net surrogate from a config.

Usage: python scripts/train_surrogate.py configs/<name>.yaml
Reads cfg.data.path (KL hash checked), writes cfg.surrogate.path (never overwrites)
and a result JSON in results/surrogate/ with train and test errors.
"""
import _threads  # noqa: F401
import sys
import time

from bracket_mcmc.fe import problem_from_config
from bracket_mcmc.io import load_checked, load_config, save_checked, seeds, write_result
from bracket_mcmc.surrogate import relative_errors, train_pcanet

t0 = time.time()
cfg = load_config(sys.argv[1])
P = problem_from_config(cfg)
D = load_checked(cfg["data"]["path"], P.basis.sha256)
T, U = D["T"], D["U"]
sc = cfg["surrogate"]
Ntr, nte = int(sc["Ntr"]), int(sc["n_test"])
net, info = train_pcanet(P, T, U, Ntr=Ntr, r=int(sc["r"]), hidden=tuple(sc["hidden"]), lrs=tuple(sc["lrs"]),
                         epochs_per_stage=int(sc["epochs_per_stage"]), batch_size=int(sc["batch_size"]),
                         alpha=float(sc["alpha"]), random_state=seeds(cfg)["train"],
                         sign_convention=sc["sign_convention"])
info["test"] = dict(samples=[Ntr, Ntr + nte], **relative_errors(P, net, T, U, range(Ntr, Ntr + nte)))
info["train"] = dict(samples=[0, nte], **relative_errors(P, net, T, U, range(nte)))
save_checked(sc["path"], P.basis.sha256, **net.arrays())
info.update(path=sc["path"], kl_sha256=P.basis.sha256)
print(info["test"], info["train"])
print("wrote", write_result("results/surrogate", cfg["name"] + "_surrogate", cfg, info, t0))
