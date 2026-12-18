"""Configs, seeds, environment capture, result files and hash-checked arrays."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
SEED_NAMES = ("data", "train", "truth", "proposals")   # spawn order: never reorder, only append
REPO = Path(__file__).resolve().parents[2]


class HashMismatch(RuntimeError):
    """A saved file was built with a different KL basis than the one in use."""


# ---------------------------------------------------------------- config and seeds
def load_config(path) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(path)
    return cfg


def seeds(cfg: dict) -> dict:
    """Seeds for each random stream.

    New runs: ``seeds: {root: <int>}``; the streams are children of
    numpy.random.SeedSequence(root), spawned in the order SEED_NAMES.
    Pilot reproduction only: ``seeds: {legacy: {data: 0, train: 0, truth: 7, proposals: 1}}``.
    Returns, per name, something ``np.random.default_rng`` accepts, and for "train"
    an int (scikit-learn needs an int random_state).
    """
    s = cfg["seeds"]
    if "legacy" in s:
        leg = s["legacy"]
        return {k: int(leg[k]) for k in SEED_NAMES}
    root = int(s["root"])
    kids = np.random.SeedSequence(root).spawn(len(SEED_NAMES))
    out = dict(zip(SEED_NAMES, kids))
    out["train"] = int(kids[SEED_NAMES.index("train")].generate_state(1)[0])
    return out


def seeds_record(cfg: dict) -> dict:
    """JSON-safe description of the seeds actually used."""
    s = seeds(cfg)
    rec = {}
    for k, v in s.items():
        if isinstance(v, np.random.SeedSequence):
            rec[k] = dict(entropy=int(v.entropy), spawn_key=list(v.spawn_key))
        else:
            rec[k] = int(v)
    return dict(config=cfg["seeds"], streams=rec)


# ---------------------------------------------------------------- environment
def set_thread_env(n: int = 1) -> None:
    """Set thread variables. Effective only before numpy is imported (scripts call it first)."""
    for v in THREAD_VARS:
        os.environ[v] = str(n)


def git_info(repo: Path = REPO) -> dict:
    """Commit hash (None if there is no commit yet) and whether the work tree is dirty."""
    def run(*a):
        p = subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True)
        return p.returncode, p.stdout.strip()
    rc, head = run("rev-parse", "--verify", "-q", "HEAD^{commit}")
    commit = head if rc == 0 and len(head) == 40 else None
    rc2, st = run("status", "--porcelain", "--untracked-files=no")
    return dict(commit=commit, dirty=bool(st) if rc2 == 0 else None)


def environment() -> dict:
    import scipy
    import sklearn
    env = dict(python=platform.python_version(), platform=platform.platform(),
               numpy=np.__version__, scipy=scipy.__version__, scikit_learn=sklearn.__version__,
               pyyaml=yaml.__version__, cpu_count=os.cpu_count(),
               thread_env={v: os.environ.get(v) for v in THREAD_VARS})
    try:
        from threadpoolctl import threadpool_info
        env["threadpools"] = [{k: x.get(k) for k in ("user_api", "internal_api", "version", "num_threads")}
                              for x in threadpool_info()]
    except Exception as e:  # pragma: no cover
        env["threadpools"] = f"unavailable: {e}"
    try:
        with open("/proc/cpuinfo") as f:
            env["cpu"] = next((l.split(":", 1)[1].strip() for l in f if l.startswith("model name")), None)
    except OSError:
        env["cpu"] = None
    return env


# ---------------------------------------------------------------- results
def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    return x


def write_result(directory, name: str, cfg: dict, payload: dict, t_start: float, extra: dict | None = None) -> Path:
    """Write one JSON result; never overwrites (timestamped name, exclusive create)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = directory / f"{name}_{stamp}.json"
    k = 1
    while path.exists():
        path = directory / f"{name}_{stamp}_{k}.json"
        k += 1
    rec = dict(name=name, created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
               config={k: v for k, v in cfg.items() if not k.startswith("_")},
               config_path=cfg.get("_config_path"), seeds=seeds_record(cfg) if "seeds" in cfg else None,
               git=git_info(), environment=environment(), wall_time_s=time.time() - t_start)
    if extra:
        rec.update(extra)
    rec["result"] = payload
    with open(path, "x") as f:
        json.dump(_jsonable(rec), f, indent=1)
    return path


# ---------------------------------------------------------------- arrays with the KL hash
def save_checked(path, kl_sha256: str, overwrite: bool = False, **arrays) -> Path:
    """Save arrays with the KL basis hash. Refuses to overwrite unless asked."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; refusing to overwrite")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        np.savez(f, kl_sha256=np.array(kl_sha256), **arrays)
    return path


def load_checked(path, kl_sha256: str) -> dict:
    """Load arrays saved by save_checked; raise HashMismatch if the KL basis differs."""
    with np.load(path) as D:
        if "kl_sha256" not in D.files:
            raise HashMismatch(f"{path} has no KL hash")
        saved = str(D["kl_sha256"])
        if saved != kl_sha256:
            raise HashMismatch(f"{path}: KL basis hash {saved[:12]}... != expected {kl_sha256[:12]}...")
        return {k: D[k] for k in D.files if k != "kl_sha256"}
