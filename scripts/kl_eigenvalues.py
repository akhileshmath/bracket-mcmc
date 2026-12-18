"""Write the KL eigenvalue table (groups of equal eigenvalues, valid cuts d).

Usage: python scripts/kl_eigenvalues.py [--n 64] [--ell 0.3] [--out results/kl/eigenvalues_n64_l0.3.json]
Never overwrites.
"""
import _threads  # noqa: F401  (sets thread variables before numpy)
import argparse
import json
import time
from pathlib import Path

from bracket_mcmc import kl
from bracket_mcmc.io import environment, git_info, _jsonable

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--ell", type=float, default=0.3)
ap.add_argument("--max-cumulative", type=int, default=100)
ap.add_argument("--out", default=None)
a = ap.parse_args()
out = Path(a.out or f"results/kl/eigenvalues_n{a.n}_l{a.ell}.json")
t0 = time.time()
w, _ = kl.eig_1d(a.n, a.ell)
rows = kl.eigenvalue_table(w)
total = float(sum(r["eigenvalue"] * r["multiplicity"] for r in rows))
valid = [r["cumulative"] for r in rows if 16 <= r["cumulative"] <= 64]
cum_val, explained = 0.0, {}
for r in rows:
    cum_val += r["eigenvalue"] * r["multiplicity"]
    explained[r["cumulative"]] = cum_val
rec = dict(
    description=("2D KL eigenvalues lambda_(i,j) = w_i w_j of the separable exponential covariance on the "
                 "n x n cell centres, grouped by relative gap <= kl.TIE_RTOL. A cut d is valid if it falls "
                 "between groups. 'explained' = sum of the first d eigenvalues (the total is 1)."),
    label="observed numerically",
    n=a.n, ell=a.ell, tie_rtol=kl.TIE_RTOL,
    eigenvalues_1d=w.tolist(),
    one_d_all_distinct=bool(all(w[k] > w[k + 1] * (1 + kl.TIE_RTOL) for k in range(len(w) - 1))),
    total=total,
    valid_cuts_16_64=valid,
    explained_at={str(d): explained.get(d) for d in (15, 16, 17)} | {"note": "d=16 is not a cut; value is sum of first 16 sorted"},
    groups=[dict(r, explained=explained[r["cumulative"]]) for r in rows if r["cumulative"] - r["multiplicity"] < a.max_cumulative],
    git=git_info(), environment=environment(), wall_time_s=time.time() - t0)
import numpy as np
Ls = np.sort(np.outer(w, w).ravel())[::-1]
rec["explained_at"]["16"] = float(Ls[:16].sum())
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "x") as f:
    json.dump(_jsonable(rec), f, indent=1)
print("wrote", out, "| valid cuts:", valid, "| explained d=17:", rec["explained_at"]["17"])
