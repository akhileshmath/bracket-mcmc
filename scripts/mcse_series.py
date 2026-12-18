"""Diagnostic only (pilot/ is not modified). Re-run the pilot's own chains to get
per-step series, check them against the mc3.py output, and compute Monte Carlo
standard errors (MCSE).

Usage (from a pilot run dir holding net{SS}.npz):
  SS=.. python mcse_series.py CASE noise NS beta MC3_STDOUT OUT_JSON

Series:
  fe.acc   : accept indicators of mc.run('full')           -> batch means
  P_w.its  : per-step PCG iterations of mc.run('P_w')       -> batch means
  DAg_its  : per-step PCG iterations of mc3.DAg (bracketed) -> batch means
  iact_full: median over 16 components of mc2.iact(chain)   -> NOT a mean; approximate
             SE from the Madras-Sokal formula var(tau) ~ 2(2M+1)/N tau^2, with M the
             summation window where mc2.iact stops (for the median, the mean SE of the
             two middle components).
DAg and iact are taken as source text from mc3.py / mc2.py (unchanged) and executed
here, because importing those modules runs the whole experiment.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
import ast, json, os, sys, time
import numpy as np

case, noise, NS, beta, mc3_out, out_json = sys.argv[1:]
if os.path.exists(out_json):
    sys.exit(f"refusing to overwrite {out_json}")
sys.path.insert(0, os.getcwd())
sys.argv = ["mc.py", noise, NS, beta]
import mc  # noqa: E402


def extract(path, name):
    src = open(path).read()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(src, node)


marks = []


class _RNG:
    def __init__(self, g): self.g = g
    def standard_normal(self, *a, **k):
        marks.append(mc.its)          # PCG count at the start of each step
        return self.g.standard_normal(*a, **k)
    def random(self, *a, **k): return self.g.random(*a, **k)


class _Random:
    def default_rng(self, seed=None): return _RNG(np.random.default_rng(seed))


class _NP:
    random = _Random()
    def __getattr__(self, n): return getattr(np, n)


ns = dict(vars(mc)); ns["mc"] = mc; ns["np"] = _NP()
exec(extract("mc3.py", "DAg"), ns)
ns2 = dict(vars(mc)); exec(extract("mc2.py", "iact"), ns2)
iact = ns2["iact"]


def iact_window(x):
    """Same estimator as mc2.iact, also returning the window M where it stops."""
    x = x - x.mean(); N = len(x); f = np.fft.rfft(x, 2 * N); c = np.fft.irfft(f * np.conj(f))[:N]; c /= c[0]; t = 1.0
    M = 0
    for k in range(1, N - 1, 2):
        s = c[k] + c[k + 1]
        if s < 0: break
        t += 2 * s; M = k + 1
    return t, M


def batch_means(x, B):
    x = np.asarray(x, float); b = len(x) // B; m = x[:b * B].reshape(B, b).mean(1)
    return dict(n_batches=B, batch_size=b, mean=float(x.mean()), mcse=float(m.std(ddof=1) / np.sqrt(B)))


t0 = time.time()
full = mc.run("full"); t_full = time.time() - t0
pw = mc.run("P_w")
marks.clear(); mc.its = 0
dec_g, pro, it = ns["DAg"](0)
dag_per = np.diff(np.array(marks + [mc.its]))
N = int(NS)

ref = [json.loads(l) for l in open(mc3_out).read().strip().splitlines()]
taus = [iact_window(full["chain"][:, j]) for j in range(mc.d)]
iact_full = float(np.median([iact(full["chain"][:, j]) for j in range(mc.d)]))
checks = {
    "fe.acc": (float(full["acc"]), ref[0]["fe"]["acc"]),
    "iact_full": (iact_full, ref[0]["iact_full"]),
    "P_w.its": (float(pw["its"]), ref[0]["P_w"]["its"]),
    "DAg_its": (float(it), ref[1]["DAg_its"]),
    "promoted": (float(pro), ref[1]["promoted"]),
    "DAg per-step sum": (float(dag_per.mean()), ref[1]["DAg_its"]),
    "iact_window tau == mc2.iact": (float(np.median([t for t, _ in taus])), iact_full),
}
ok = all(a == b for a, b in checks.values())
print("series reproduce mc3.py output exactly:", ok, {k: v for k, v in checks.items()}, flush=True)

order = np.argsort([t for t, _ in taus]); mid = order[[mc.d // 2 - 1, mc.d // 2]]
se_mid = [taus[j][0] * np.sqrt(2 * (2 * taus[j][1] + 1) / N) for j in mid]
res = dict(case=case, args=dict(noise=float(noise), NS=N, beta=float(beta), SS=os.environ.get("SS")),
           series_match_mc3_output=ok, checks={k: dict(series=a, mc3=b) for k, (a, b) in checks.items()},
           stats={})
for name, x in [("fe.acc", full["dec"].astype(float)), ("P_w.its", pw["per"]), ("DAg_its", dag_per)]:
    res["stats"][name] = dict(value=float(np.mean(x)), batch_means=[batch_means(x, B) for B in (10, 20)])
res["stats"]["iact_full"] = dict(
    value=iact_full, method="Madras-Sokal approximation, mean of the two middle components (not batch means)",
    approx_se=float(np.mean(se_mid)),
    middle_components=[dict(component=int(j), tau=float(taus[j][0]), window_M=int(taus[j][1])) for j in mid])
res["wall_time_s"] = time.time() - t0
with open(out_json, "x") as f:
    json.dump(res, f, indent=1)
print("wrote", out_json, flush=True)
