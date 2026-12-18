"""Diagnostic only (does not modify pilot/). Rebuild the KL basis of common.py with a
different ordering of tied modes, then run only the FE chain of mc.py (case args).

Usage (from the pilot run dir that holds net1.npz):
  SS=1 python diag_kl_order.py VARIANT noise NS beta
VARIANT: default | stable | swap  (swap = reverse order inside every tied pair)
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, os
variant, *margs = sys.argv[1:]
sys.path.insert(0, os.getcwd())
import numpy as np
import common


def kl_variant(ell=0.3, s=1.0):
    n, h, d = common.n, common.h, common.d
    x = (np.arange(n) + .5) / n
    C = np.exp(-np.abs(x[:, None] - x[None]) / ell) * h
    w, V = np.linalg.eigh(C); w = w[::-1]; V = V[:, ::-1] / np.sqrt(h)
    L = np.outer(w, w).ravel()
    if variant == "default":
        idx = np.argsort(-L)
    elif variant == "stable":
        idx = np.argsort(-L, kind="stable")
    elif variant == "swap":
        idx = np.argsort(-L, kind="stable")
        # within ties, take the larger flat index first
        idx = np.array(sorted(range(L.size), key=lambda k: (-L[k], -k)))
    idx = idx[:d]
    M = np.stack([np.sqrt(L[k]) * np.outer(V[:, k // n], V[:, k % n]).ravel() for k in idx], 1)
    return s * M, [(int(k // n), int(k % n)) for k in idx]


M, modes = kl_variant(s=common.SS)
print("variant", variant, "same M as common.py:", np.array_equal(M, common.M), "modes", modes, flush=True)
common.M = M
sys.argv = ["mc.py"] + margs
import mc
full = mc.run("full")
print("variant", variant, "fe.acc", full["acc"], flush=True)
