"""Training data and the PCA-Net surrogate (energy-type POD basis + MLP on coefficients).

Arithmetic follows the pilot (data.py, train.py, mc.py net()) operation by operation.
The only additions are optional: a sign convention on the POD eigenvectors and a
training-set error. The pilot settings switch the sign convention off.
"""
from __future__ import annotations

import time
import warnings

import numpy as np

from .fe import weights
from .kl import sign_fix


def generate_dataset(problem, N: int, rng: np.random.Generator, dtype: str = "float64"):
    """N prior samples theta ~ N(0, I) and their FE solutions (one direct solve each)."""
    m, d = problem.m, problem.d
    T = rng.standard_normal((N, d))
    t0 = time.time()
    U = np.empty((N, m * m), dtype)
    c = []
    b = problem.grid.b.ravel()
    for i in range(N):
        a = problem.coef(T[i])
        c.append(a.max() / a.min())
        U[i] = problem.solve(weights(a), b)
    s_per_solve = (time.time() - t0) / N
    # operator sanity check on the last sample (pilot data.py)
    w = weights(a)
    u = problem.solve(w, b).reshape(m, m)
    resid = abs(problem.amul(w, u) - problem.grid.b).max() / problem.grid.h ** 2
    info = dict(s_per_solve=s_per_solve, prior_contrast_median=float(np.median(c)),
                prior_contrast_q95=float(np.quantile(c, .95)),
                KL_var_explained=float(problem.basis.explained), resid=float(resid))
    return T, U, info


class PCANet:
    """u(theta) ~ mu + B (MLP(theta) * sc); B has energy-orthonormal-type columns."""

    def __init__(self, mu, B, sc, W, m: int):
        self.mu, self.B, self.sc, self.W, self.m = mu, B, sc, W, m

    def __call__(self, t):
        """Starting guess (m, m) for PCG (pilot mc.py net())."""
        z = t
        W = self.W
        for c, q in W[:-1]:
            z = np.tanh(z @ c + q)
        return (self.mu + self.B @ ((z @ W[-1][0] + W[-1][1]) * self.sc)).reshape(self.m, self.m)

    def predict_flat(self, t):
        """Prediction as in pilot train.py f() (used for the reported errors)."""
        z = t
        W = self.W
        for c, q in W[:-1]:
            z = np.tanh(z @ c + q)
        z = z @ W[-1][0] + W[-1][1]
        return self.mu + (z * self.sc) @ self.B.T

    def arrays(self) -> dict:
        out = dict(mu=self.mu, B=self.B, sc=self.sc)
        out.update({f"W{i}": c for i, (c, _) in enumerate(self.W)})
        out.update({f"b{i}": q for i, (_, q) in enumerate(self.W)})
        return out

    @classmethod
    def from_arrays(cls, D, m: int):
        nl = sum(1 for k in D if str(k).startswith("W"))
        return cls(D["mu"], D["B"], D["sc"], [(D[f"W{i}"], D[f"b{i}"]) for i in range(nl)], m)


def train_pcanet(problem, T, U, Ntr: int = 5000, r: int = 60, hidden=(384, 384),
                 lrs=(2e-3, 1e-3, 5e-4, 2e-4, 5e-5), epochs_per_stage: int = 60,
                 batch_size: int = 100, alpha: float = 1e-7, random_state: int = 0,
                 sign_convention: str = "largest_abs_positive", log=print):
    """Train the PCA-Net exactly as pilot train.py. Returns (net, info)."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPRegressor

    g = problem.grid
    m, S, iL = g.m, g.S, g.iL
    U = U.astype(float)
    mu = U[:Ntr].mean(0)
    X = (U[:Ntr] - mu)
    L = np.stack([(S @ ((S @ x.reshape(m, m) @ S) / np.sqrt(iL)) @ S).ravel() for x in X])  # Lap^{1/2} x
    C = L @ L.T
    w, V = np.linalg.eigh(C)
    w = w[::-1][:r]
    V = V[:, ::-1][:, :r]
    if sign_convention == "largest_abs_positive":
        V = sign_fix(V)
    elif sign_convention != "none":
        raise ValueError(f"unknown sign_convention {sign_convention!r}")
    pod_lost = 1 - w.sum() / np.trace(C)
    log(f"POD energy lost {pod_lost}")
    B = (X.T @ V) / np.sqrt(w)
    co = V * np.sqrt(w)
    sc = co[:, 0].std()
    net = MLPRegressor(hidden_layer_sizes=tuple(hidden), activation='tanh', learning_rate_init=lrs[0],
                       batch_size=batch_size, max_iter=80, alpha=alpha, random_state=random_state, tol=0,
                       n_iter_no_change=10 ** 6, warm_start=True)
    t = time.time()
    stages = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for lr in lrs:
            net.set_params(learning_rate_init=lr, max_iter=epochs_per_stage)
            net.fit(T[:Ntr], co / sc)
            stages.append(dict(lr=lr, loss=float(net.loss_), t_s=time.time() - t))
            log(f"{lr} {net.loss_} {time.time() - t}")
    W = [(c, b0) for c, b0 in zip(net.coefs_, net.intercepts_)]
    model = PCANet(mu, B, sc, W, m)
    info = dict(POD_energy_lost=float(pod_lost), loss_per_stage=stages,
                final_train_loss=stages[-1]["loss"], n_train=Ntr, r=r)
    return model, info


def relative_errors(problem, model: PCANet, T, U, idx):
    """Relative energy error and relative observation error at samples idx (pilot train.py)."""
    m, K = problem.m, problem.grid.K
    e, o = [], []
    for i in idx:
        wt = weights(problem.coef(T[i]))
        Ui = np.asarray(U[i], dtype=np.float64)
        du = (model.predict_flat(T[i]) - Ui).reshape(m, m)
        uu = Ui.reshape(m, m)
        e.append(np.sqrt((du * problem.amul(wt, du)).sum() / (uu * problem.amul(wt, uu)).sum()))
        o.append(np.linalg.norm(K @ du.ravel()) / np.linalg.norm(K @ uu.ravel()))
    return dict(rel_energy_err_median=float(np.median(e)), rel_energy_err_q95=float(np.quantile(e, .95)),
                rel_obs_err_median=float(np.median(o)), rel_obs_err_q95=float(np.quantile(o, .95)))
