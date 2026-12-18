"""Combine scratch/mcse/case{A,B,C}.json with the saved pilot values into one result file.

Usage: python make_mcse_report.py OUT.json   (run from the repo root; never overwrites)
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
import json, os, platform, subprocess, sys
from datetime import datetime, timezone

out = sys.argv[1]
if os.path.exists(out):
    sys.exit(f"refusing to overwrite {out}")
old_dir = "pilot/bracket_mcmc_pilot/results"


def old(case):
    if case == "C":
        l = open(f"{old_dir}/caseC_all.json").read().strip().splitlines()
        return json.loads(l[0]), json.loads(l[1])
    return (json.load(open(f"{old_dir}/case{case}_chains.json")),
            json.load(open(f"{old_dir}/case{case}_delayed_acceptance.json")))


def sh(c):
    return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()


cases = {}
for case, (ss, args, rd) in {"A": ("1", "0.05 20000 0.08", "scratch/pilot_run"),
                             "B": ("1", "0.01 20000 0.02", "scratch/pilot_run_caseB"),
                             "C": ("2", "0.05 6000 0.05", "scratch/pilot_run_caseC")}.items():
    r = json.load(open(f"scratch/mcse/case{case}.json"))
    ch, da = old(case)
    oldv = {"fe.acc": ch["fe"]["acc"], "iact_full": ch["iact_full"], "P_w.its": ch["P_w"]["its"], "DAg_its": da["DAg_its"]}
    rows = {}
    for k, s in r["stats"].items():
        o = oldv[k]; d = abs(s["value"] - o)
        if "batch_means" in s:
            ses = [dict(method=f"batch means, {b['n_batches']} batches of {b['batch_size']}", mcse=b["mcse"],
                        diff_over_mcse=d / b["mcse"], old_within_2mcse=bool(d <= 2 * b["mcse"]))
                   for b in s["batch_means"]]
        else:
            ses = [dict(method=s["method"], mcse=s["approx_se"], diff_over_mcse=d / s["approx_se"],
                        old_within_2mcse=bool(d <= 2 * s["approx_se"]), middle_components=s["middle_components"])]
        rows[k] = dict(new=s["value"], old=o, abs_diff=d, uncertainty=ses)
    cases[case] = dict(
        command=(f"cd {rd}/bracket_mcmc_pilot && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
                 f"SS={ss} python ../../../scripts/mcse_series.py {case} {args} ../../logs/case{case}_03_mc3.stdout "
                 f"../../mcse/case{case}.json"),
        harness_wall_time_s=r["wall_time_s"], series_match_mc3_output=r["series_match_mc3_output"],
        checks=r["checks"], stats=rows)

import numpy, scipy, sklearn
rep = dict(
    created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    label="observed numerically",
    description=("Monte Carlo standard errors (MCSE) of the reproduced pilot runs, and whether the saved pilot "
                 "value lies within 2 MCSE of the new value. Per-step series were obtained by re-running the "
                 "pilot's own unchanged functions (mc.run, mc3.DAg, mc2.iact) in scripts/mcse_series.py; "
                 "their averages equal the mc3.py output exactly (series_match_mc3_output)."),
    caveats=[
        "MCSE describes only the new chain. The old value has its own Monte Carlo error, so a fair two-sample "
        "test would use about sqrt(2) x MCSE if both errors are similar.",
        "Batch means is reliable only when the batch size is much larger than the IACT of the series. The batch "
        "sizes here (300-2000) are close to the parameter IACT (400-1000), so the MCSE may be underestimated.",
        "iact_full is a median of IACT estimates, not a mean, so batch means does not apply. Its uncertainty "
        "is the Madras-Sokal approximation var(tau) ~ 2(2M+1)/N tau^2, which is rough.",
        "The comparison is meaningful only if old and new runs sample the same posterior. If the KL basis "
        "differs (see notes/reproduction.md), they do not, and the test cannot tell this apart from MC noise.",
    ],
    git_commit=sh("git rev-parse --verify -q HEAD") or None,
    environment=dict(python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__,
                     scikit_learn=sklearn.__version__,
                     thread_env="OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"),
    seeds="pilot defaults: default_rng(7) truth/noise, default_rng(1) proposals and uniforms (FE, P_w, DAg)",
    cases=cases,
)
with open(out, "x") as f:
    json.dump(rep, f, indent=1)
print("wrote", out)
for c, v in cases.items():
    for k, s in v["stats"].items():
        print(c, f"{k:10s} new {s['new']:.6g}  old {s['old']:.6g}  " +
              "  ".join(f"[{u['method'][:26]}] mcse {u['mcse']:.3g} |d|/mcse {u['diff_over_mcse']:.2f} within2={u['old_within_2mcse']}"
                        for u in s["uncertainty"]))
