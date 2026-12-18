"""Chains: FE (reference), surrogate-only, bracketed, delayed acceptance (exact and bracketed).

All chains use preconditioned Crank-Nicolson (pCN) proposals
q = sqrt(1 - beta^2) t + beta xi, with xi ~ N(0, I), and the prior N(0, I).
Chains built with the same ``seed`` see the same proposals and uniforms
(common random numbers), so their accept/reject decisions can be compared.

Stall behaviour (unchanged from the pilot until Phase 3):
* bracketed MH chain (``run_chain``): after ``max_refine`` refinements the step is
  REJECTED and counted in ``viol``. This is not decision-exact; Phase 3 replaces it
  by a direct FE solve.
* bracketed delayed acceptance (``dag``): raises RuntimeError.

Arithmetic follows the pilot (mc.py, mc2.py, mc3.py) operation by operation.
"""
from __future__ import annotations

import time

import numpy as np

from .bounds import Counter
from .bracket import PD, Primal, Target
from .fe import weights

MODES = ("full", "sur", "P_w", "P_c", "PD_w", "PD_c")


def synthetic_data(problem, rel: float, seed):
    """True theta, noise level and noisy local averages (pilot mc.py).

    sigma = rel * max |G(theta_true)|; y = G + sigma * N(0, I).
    """
    rng = np.random.default_rng(seed)
    tt = rng.standard_normal(problem.d)
    ut = problem.solve(weights(problem.coef(tt)), problem.grid.b.ravel())
    G = problem.grid.K @ ut
    sig = rel * np.abs(G).max()
    y = G + sig * rng.standard_normal(problem.grid.K.shape[0])
    return tt, y, sig


def _maker(target: Target, mode: str, counter: Counter):
    return {"P_w": lambda q: Primal(target, q, True, counter),
            "P_c": lambda q: Primal(target, q, False, counter),
            "PD_w": lambda q: PD(target, q, True, counter),
            "PD_c": lambda q: PD(target, q, False, counter)}[mode]


def run_chain(target: Target, t0, mode: str, NS: int, beta: float, seed, max_refine: int = 400):
    """pCN chain started at t0. ``mode`` in MODES (pilot mc.run)."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    d = len(t0)
    counter = Counter()
    r = np.random.default_rng(seed)
    acc = 0; chain = []; dec = []; und = 0; per = []; viol = 0; W0 = []
    t = np.array(t0, dtype=np.float64, copy=True)
    if mode == "full":
        cur = target.phi(t)
    elif mode == "sur":
        cur = target.phi_surrogate(t)
    else:
        mk = _maker(target, mode, counter)
        cur = mk(t)
    for _ in range(NS):
        q = np.sqrt(1 - beta ** 2) * t + beta * r.standard_normal(d)
        lu = np.log(r.random())
        if mode in ("full", "sur"):
            new = target.phi(q) if mode == "full" else target.phi_surrogate(q)
            A = lu < cur - new
        else:
            i0 = counter.its
            new = mk(q)
            W0.append((cur.hi - cur.lo) + (new.hi - new.lo))
            k = 0
            while True:
                if lu < cur.lo - new.hi:
                    A = True; break
                if lu >= cur.hi - new.lo:
                    A = False; break
                k += 1
                if k > max_refine:            # stall: rejected (pilot behaviour, Phase 3 changes it)
                    A = False; viol += 1; break
                (cur if cur.hi - cur.lo > new.hi - new.lo else new).refine()
            und += k > 0
            per.append(counter.its - i0)
        if A:
            t, cur = q, new
            acc += 1
        dec.append(A)
        chain.append(t.copy())
    return dict(acc=acc / NS, dec=np.array(dec), chain=np.array(chain), und=und / NS,
                its=counter.its / NS, per=np.array(per), W0=np.array(W0), viol=viol)


def delayed_acceptance(target: Target, t0, NS: int, beta: float, seed):
    """Two-stage delayed acceptance with a direct FE solve at stage 2 (pilot mc2.DA)."""
    d = len(t0)
    r = np.random.default_rng(seed)
    t = np.array(t0, dtype=np.float64, copy=True)
    fs = target.phi_surrogate
    c = target.phi(t); cs = fs(t); pro = acc = 0; ch = []
    for _ in range(NS):
        q = np.sqrt(1 - beta ** 2) * t + beta * r.standard_normal(d)
        ns = fs(q)
        if np.log(r.random()) < cs - ns:
            pro += 1
            new = target.phi(q)
            if np.log(r.random()) < (c - new) - (cs - ns):
                t, c, cs = q, new, ns
                acc += 1
        ch.append(t.copy())
    return pro / NS, acc / NS, np.array(ch)


def dag(target: Target, t0, NS: int, beta: float, seed, exact: bool = False, max_refine: int = 400):
    """Delayed acceptance; stage 2 by direct FE solve (exact) or by brackets (pilot mc3.DAg).

    Returns (decisions, promoted fraction, mean PCG iterations per step, per-step iterations).
    A stalled bracket raises RuntimeError (pilot behaviour).
    """
    d = len(t0)
    counter = Counter()
    r = np.random.default_rng(seed)
    t = np.array(t0, dtype=np.float64, copy=True)
    fs = target.phi_surrogate
    cs = fs(t); pro = 0; dec = []; per = []
    cur = target.phi(t) if exact else Primal(target, t, True, counter)
    for _ in range(NS):
        i0 = counter.its
        q = np.sqrt(1 - beta ** 2) * t + beta * r.standard_normal(d)
        ns = fs(q)
        A = False
        if np.log(r.random()) < cs - ns:
            pro += 1
            l2 = np.log(r.random()) + (cs - ns)
            if exact:
                new = target.phi(q)
                A = l2 < cur - new
            else:
                new = Primal(target, q, True, counter)
                k = 0
                while True:
                    if l2 < cur.lo - new.hi:
                        A = True; break
                    if l2 >= cur.hi - new.lo:
                        A = False; break
                    k += 1
                    if k > max_refine:
                        raise RuntimeError("bracket refinement stalled in delayed acceptance")
                    (cur if cur.hi - cur.lo > new.hi - new.lo else new).refine()
        if A:
            t, cur, cs = q, new, ns
        dec.append(A)
        per.append(counter.its - i0)
    return np.array(dec), pro / NS, counter.its / NS, np.array(per)


def iact(x) -> float:
    """Integrated autocorrelation time, Geyer initial positive sequence (pilot mc2.iact)."""
    x = x - x.mean(); N = len(x)
    f = np.fft.rfft(x, 2 * N)
    c = np.fft.irfft(f * np.conj(f))[:N]
    c /= c[0]
    t = 1.0
    for k in range(1, N - 1, 2):
        s = c[k] + c[k + 1]
        if s < 0:
            break
        t += 2 * s
    return t


def static_bound_analysis(target: Target, states, max_refine: int = 400, eps_target: float = .01):
    """At posterior states: effectivity, eps, true observation error, delta, PCG its to eps <= 0.01,
    contrast, and bound violations (pilot mc2 loop)."""
    P = target.P
    m, K, sig, b = P.m, P.grid.K, target.sig, P.grid.b
    A = {k: [] for k in "eff eps te del warm cold kap".split()}
    bad = 0
    for q in states:
        p = Primal(target, q)
        u = P.solve(p.w, b.ravel()).reshape(m, m)

        def tr(c):
            e = u - c.x
            return np.sqrt(max((e * P.amul(p.w, e)).sum(), 0))
        A["eff"].append(np.sqrt(p.c.eta2()) / tr(p.c))
        A["eps"].append(p.eps)
        A["te"].append(np.linalg.norm(K @ (u - p.c.x).ravel()) / sig)
        A["del"].append(p.rr * p.eps + .5 * p.eps ** 2)
        a = P.coef(q)
        A["kap"].append(a.max() / a.min())
        z = Primal(target, q); k = 0
        while z.eps > eps_target and k < max_refine:
            z.refine(); k += 1
            bad += np.sqrt(max(z.c.eta2(), 0)) < tr(z.c) * (1 - 1e-6) - 1e-9
        A["warm"].append(k)
        z = Primal(target, q, False); k = 0
        while z.eps > eps_target and k < max_refine:
            z.refine(); k += 1
        A["cold"].append(k)
    out = {k: [float(np.quantile(v, x)) for x in (.05, .5, .95)] for k, v in A.items()}
    out["warm_mean"] = float(np.mean(A["warm"]))
    out["cold_mean"] = float(np.mean(A["cold"]))
    out["bound_violations"] = int(bad)
    return out


def width_profile(target: Target, states, n_refine: int = 16):
    """Median bracket width after k = 0..n_refine-1 refinements, warm and cold (pilot mc3)."""
    Wd = {}
    for wm in (True, False):
        w = np.empty((len(states), n_refine))
        for i, q in enumerate(states):
            z = Primal(target, q, wm)
            for k in range(n_refine):
                w[i, k] = z.hi - z.lo
                z.refine()
        Wd["warm" if wm else "cold"] = np.quantile(w, .5, axis=0).round(4).tolist()
    return Wd


def output_constant_slack(target: Target, states):
    """Median of (cP / sqrt(a_min)) / sqrt(lambda_max(K A^{-1} K^T)) / sigma (pilot mc3)."""
    P = target.P
    K, sig = P.grid.K, target.sig
    sl = []
    for q in states:
        wq = weights(P.coef(q))
        AK = P.solve(wq, K.T.copy())
        c = np.sqrt(np.linalg.eigvalsh(K @ AK)[-1]) / sig
        sl.append(target.cP / np.sqrt(P.coef(q).min()) / c)
    return float(np.median(sl))


def pilot_experiment(target: Target, tt, NS: int, beta: float, seed, meta: dict, max_refine: int = 400,
                     keep_series: bool = False):
    """The pilot's mc3.py experiment. Returns (chains, delayed_acceptance) with the pilot's keys.

    ``meta`` supplies SS and noise for the output. The FE chain is computed once and
    reused for the width profile (the pilot recomputed the identical chain).
    """
    d = len(tt)
    R = {}
    t0 = time.time()
    F = run_chain(target, tt, "full", NS, beta, seed, max_refine)
    R["fe"] = dict(acc=F["acc"], ms=1e3 * (time.time() - t0) / NS)
    R["iact_full"] = float(np.median([iact(F["chain"][:, j]) for j in range(d)]))
    s = run_chain(target, tt, "sur", NS, beta, seed, max_refine)
    sd = F["chain"].std(0)
    R["sur_shift_sd"] = np.round(np.sort(abs(s["chain"].mean(0) - F["chain"].mean(0)) / sd)[::-1][:3], 2).tolist()
    R["sur_acc"] = s["acc"]
    series = {"fe_dec": F["dec"]}
    for md in ["P_w", "P_c", "PD_w"]:
        t0 = time.time()
        g = run_chain(target, tt, md, NS, beta, seed, max_refine)
        R[md] = dict(same=bool(np.array_equal(g["dec"], F["dec"])), its=g["its"],
                     q95=float(np.quantile(g["per"], .95)), und0=g["und"], stall=g["viol"],
                     ms=1e3 * (time.time() - t0) / NS)
        series[f"{md}_per"] = g["per"]
    p, a, ch = delayed_acceptance(target, tt, NS, beta, seed)
    R["DA"] = dict(promoted=p, acc=a, iact=float(np.median([iact(ch[:, j]) for j in range(d)])))
    th = F["chain"][::max(1, NS // 300)]
    R.update(static_bound_analysis(target, th, max_refine))
    chains = dict(SS=meta["SS"], noise=meta["noise"], beta=beta, NS=NS, **R)

    a_dec, p_ex, _, _ = dag(target, tt, NS, beta, seed, exact=True, max_refine=max_refine)
    g_dec, _, it, g_per = dag(target, tt, NS, beta, seed, exact=False, max_refine=max_refine)
    series["DAg_per"] = g_per
    th2 = F["chain"][::max(1, NS // 200)]
    da = dict(SS=meta["SS"], noise=meta["noise"], same=bool(np.array_equal(a_dec, g_dec)), promoted=p_ex,
              acc=float(a_dec.mean()), DAg_its=it, DA_fixed_its=None,   # DA_fixed_its: kept for schema parity
              width=width_profile(target, th2), const_slack=output_constant_slack(target, th2[:40]))
    if keep_series:
        return chains, da, series
    return chains, da
