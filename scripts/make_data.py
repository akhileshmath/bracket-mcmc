"""Generate training data (prior samples and FE solutions) from a config.

Usage: python scripts/make_data.py configs/<name>.yaml
Writes cfg.data.path (with the KL hash; never overwrites) and a result JSON in results/data/.
"""
import _threads  # noqa: F401
import sys
import time

import numpy as np

from bracket_mcmc.fe import problem_from_config
from bracket_mcmc.io import load_config, save_checked, seeds, write_result
from bracket_mcmc.surrogate import generate_dataset

t0 = time.time()
cfg = load_config(sys.argv[1])
P = problem_from_config(cfg)
dc = cfg["data"]
T, U, info = generate_dataset(P, int(dc["N"]), np.random.default_rng(seeds(cfg)["data"]), dc["dtype"])
save_checked(dc["path"], P.basis.sha256, T=T, U=U)
info.update(path=dc["path"], kl_sha256=P.basis.sha256, kl_modes=P.basis.modes)
print(info)
print("wrote", write_result("results/data", cfg["name"] + "_data", cfg, info, t0))
