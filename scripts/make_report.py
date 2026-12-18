"""Build results/reproduction/case{X}_{date}.json from the scratch logs.

Usage: python make_report.py CASE OUT.json   (run from the repo root)
Never overwrites an existing output file.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
import json, os, platform, re, subprocess, sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from compare_json import compare

case, out = sys.argv[1], sys.argv[2]
if os.path.exists(out):
    sys.exit(f"refusing to overwrite {out}")
root = os.getcwd()
logs = os.path.join(root, "scratch", "logs")
old_dir = os.path.join(root, "pilot", "bracket_mcmc_pilot", "results")
args = {"A": "0.05 20000 0.08", "B": "0.01 20000 0.02", "C": "0.05 6000 0.05"}[case]
SSV = {"A": "1", "B": "1", "C": "2"}[case]
run_dir = {"A": "scratch/pilot_run", "B": "scratch/pilot_run_caseB", "C": "scratch/pilot_run_caseC"}[case]


def load_old(part):
    """Saved pilot output. Case C was saved as one file with two JSON lines."""
    if case == "C":
        lines = open(os.path.join(old_dir, "caseC_all.json")).read().strip().splitlines()
        return json.loads(lines[{"chains": 0, "delayed_acceptance": 1}[part]])
    return json.load(open(os.path.join(old_dir, f"case{case}_{part}.json")))


def old_name(part):
    if case == "C":
        return f"pilot/bracket_mcmc_pilot/results/caseC_all.json (line {1 if part == 'chains' else 2})"
    return f"pilot/bracket_mcmc_pilot/results/case{case}_{part}.json"


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()
    except Exception as e:  # pragma: no cover
        return f"error: {e}"


def parse_log(name):
    txt = open(os.path.join(logs, name)).read()
    el = re.search(r"Elapsed \(wall clock\) time .*?: (\S+)", txt).group(1)
    parts = [float(p) for p in el.split(":")]
    secs = sum(p * 60 ** i for i, p in enumerate(reversed(parts)))
    rss = int(re.search(r"Maximum resident set size \(kbytes\): (\d+)", txt).group(1))
    ex = int(re.search(r"^exit=(\d+)", txt, re.M).group(1))
    return txt, dict(wall_time_s=secs, peak_rss_MB=round(rss / 1024, 1), exit_code=ex)


env_prefix = "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"
cmds = []
for step, script, extra in [("01_data", "data.py", ""), ("02_train", "train.py", ""),
                            ("03_mc3", "mc3.py", " " + args)]:
    txt, info = parse_log(f"case{case}_{step}.log")
    cmds.append(dict(command=f"cd {run_dir}/bracket_mcmc_pilot && {env_prefix} SS={SSV} python {script}{extra}",
                     log=f"scratch/logs/case{case}_{step}.log", **info))
    if step == "01_data":
        m = re.search(r"s/solve (\S+) contrast median,95% (\S+) (\S+) KL var expl (\S+)", txt)
        data_out = dict(s_per_solve=float(m.group(1)), prior_contrast_median=float(m.group(2)),
                        prior_contrast_q95=float(m.group(3)), KL_var_explained=float(m.group(4)),
                        resid=float(re.search(r"^resid (\S+)", txt, re.M).group(1)))
    if step == "02_train":
        m = re.search(r"rel energy err median/95% (\S+) (\S+)\s+rel obs err (\S+) (\S+)", txt)
        losses = [dict(lr=float(a), loss=float(b), t_s=float(c)) for a, b, c in
                  re.findall(r"^(\d[\d.e-]*) (\d[\d.e-]*) (\d[\d.]*)$", txt, re.M)]
        train_out = dict(POD_energy_lost=float(re.search(r"POD energy lost (\S+)", txt).group(1)),
                         test_rel_energy_err_median=float(m.group(1)), test_rel_energy_err_q95=float(m.group(2)),
                         test_rel_obs_err_median=float(m.group(3)), test_rel_obs_err_q95=float(m.group(4)),
                         final_train_loss=losses[-1]["loss"] if losses else None, loss_per_stage=losses,
                         note=("test = samples 5000..5499 of data1.npz; train errors are not printed by "
                               "train.py (only the MLP training loss). The pilot saved no surrogate "
                               "errors, so there is no old value to compare."))

lines = open(os.path.join(logs, f"case{case}_03_mc3.stdout")).read().strip().splitlines()
new = {"chains": json.loads(lines[0]), "delayed_acceptance": json.loads(lines[1])}

CAUSE_TIMING = ("platform: different CPU / machine. Not expected to match. The pilot's machine, "
                "library versions and thread settings are not recorded.")
CAUSE_CHAIN = ("chain divergence: the reproduced FE chain makes different accept/reject decisions "
               "(fe.acc differs), so every chain statistic differs. Most likely: library version / "
               "platform, either (i) a different KL basis, because common.kl() depends on the tie order "
               "of np.argsort (non-stable) and on the eigenvector signs of np.linalg.eigh, or (ii) a "
               "rounding-level difference that flips one MH decision near the threshold, after which "
               "the chain diverges. Not an unset seed (all seeds used here are fixed and the run is "
               "deterministic on this machine). Not confirmed: the pilot's environment is unknown.")
tables = {}
for part in ("chains", "delayed_acceptance"):
    rows = compare(load_old(part), new[part])
    for r in rows:
        r["cause"] = None if r["status"] == "match" else (CAUSE_TIMING if r["timing"] else CAUSE_CHAIN)
    tables[part] = dict(old_file=old_name(part),
                        new_output=new[part], rows=rows,
                        counts={s: sum(r["status"] == s for r in rows) for s in ("match", "close", "DIFFERENT")})

import glob
diag = {}
for f in sorted(glob.glob(os.path.join(logs, f"diag_case{case}_kl_*.log"))):
    t = open(f).read()
    v = re.search(r"variant (\S+) fe.acc (\S+)", t)
    if v:
        diag[v.group(1)] = dict(fe_acc=float(v.group(2)), log="scratch/logs/" + os.path.basename(f),
                                modes=re.search(r"modes (\[.*\])", t).group(1))
if diag:
    diag = dict(purpose=("Test whether the KL tie order explains the difference: rebuild M with another order "
                         "of exactly tied modes, rerun only the FE chain (scripts/diag_kl_order.py). "
                         "pilot/ not modified."),
                pilot_fe_acc=load_old("chains")["fe"]["acc"],
                variants=diag,
                conclusion=None)
    hit = [k for k, v in diag["variants"].items() if k != "default" and v["fe_acc"] == diag["pilot_fe_acc"]]
    accs = [v["fe_acc"] for v in diag["variants"].values()]
    diag["conclusion"] = ((f"variant(s) {hit} reproduce the pilot fe.acc exactly." if hit else
                           "No tested variant reproduces the pilot fe.acc, so the tie order is NOT confirmed as the "
                           "cause (only 2 of 2^7 possible tie orders tested; eigenvector signs not tested). ")
                          + f"Observed sensitivity: fe.acc ranges {min(accs)}..{max(accs)} over tie orders alone. "
                          + ("The 'default' variant equals the unchanged code; rerunning it reproduced the new fe.acc, "
                             "so the run is deterministic on this machine." if "default" in diag["variants"] else ""))
from threadpoolctl import threadpool_info
import numpy, scipy, sklearn, yaml
report = dict(
    case=case,
    created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    description=f"Phase 1 reproduction of pilot case {case}, unchanged code, compared key by key.",
    thresholds=dict(match="rel_diff <= 1e-10", close="rel_diff <= 1e-6", DIFFERENT="otherwise",
                    rel_diff="|new-old|/|old| (abs diff if old == 0)"),
    git_commit=sh("git rev-parse --verify -q HEAD") or None,
    git_commit_note="no commit existed in the repository when this run was made" if not sh("git rev-parse --verify -q HEAD") else None,
    pilot_code="pilot/bracket_mcmc_pilot (frozen, unedited); run in a copy under " + run_dir,
    seeds_in_pilot_code=dict(data_py="default_rng(0)", train_py="MLPRegressor random_state=0",
                             mc_py="default_rng(7) truth+noise, default_rng(1) proposals/uniforms",
                             mc2_DA="default_rng(1)", mc3_DAg="default_rng(1)"),
    environment=dict(
        os=sh(". /etc/os-release && echo $PRETTY_NAME") + " (WSL2), kernel " + platform.release(),
        cpu=sh("lscpu | sed -n 's/Model name: *//p'"), logical_cpus=os.cpu_count(),
        ram=sh("free -h | awk '/Mem:/{print $2}'"),
        gpu=sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader") + " (not used)",
        python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__,
        scikit_learn=sklearn.__version__, pyyaml=yaml.__version__,
        thread_env=env_prefix,
        threadpools=[{k: x.get(k) for k in ("user_api", "internal_api", "version", "num_threads", "filepath")}
                     for x in threadpool_info()]),
    commands=cmds,
    data_py_output=data_out,
    surrogate=train_out,
    comparison=tables,
    diagnostics=diag,
)
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "x") as f:
    json.dump(report, f, indent=1)
print("wrote", out)
for p, t in tables.items():
    print(p, t["counts"])
