"""Configs, seeds and result files."""
import json
import re

import numpy as np

from bracket_mcmc.io import git_info, load_config, seeds, write_result

from conftest import REPO


def test_git_commit_is_a_hash_or_none_never_head():
    g = git_info()
    assert g["commit"] is None or re.fullmatch(r"[0-9a-f]{40}", g["commit"])


def test_write_result_never_overwrites_and_records_env(tmp_path):
    cfg = load_config(REPO / "configs" / "default_caseA.yaml")
    p1 = write_result(tmp_path, "x", cfg, {"v": np.float64(1.5)}, 0.0)
    p2 = write_result(tmp_path, "x", cfg, {"v": 2}, 0.0)
    assert p1 != p2 and p1.exists() and p2.exists()
    r = json.loads(p1.read_text())
    assert r["result"]["v"] == 1.5
    assert r["git"]["commit"] != "HEAD"
    for k in ("numpy", "scipy", "scikit_learn", "python", "thread_env", "threadpools"):
        assert k in r["environment"]
    assert r["seeds"]["config"] == {"root": 20261218}
    assert r["config"]["kl"]["d"] == 17


def test_seeds_derive_from_one_root_and_are_reproducible():
    cfg = load_config(REPO / "configs" / "default_caseA.yaml")
    s1, s2 = seeds(cfg), seeds(cfg)
    for k in ("data", "truth", "proposals"):
        a = np.random.default_rng(s1[k]).standard_normal(5)
        b = np.random.default_rng(s2[k]).standard_normal(5)
        assert np.array_equal(a, b)
    draws = {k: np.random.default_rng(s1[k]).standard_normal(3).tolist() for k in ("data", "truth", "proposals")}
    assert len({tuple(v) for v in draws.values()}) == 3          # independent streams
    assert isinstance(s1["train"], int)


def test_pilot_configs_use_pilot_settings():
    for case in "ABC":
        cfg = load_config(REPO / "configs" / f"pilot_case{case}.yaml")
        assert cfg["kl"]["d"] == 16 and cfg["kl"]["order"] == "pilot"
        assert seeds(cfg) == dict(data=0, train=0, truth=7, proposals=1)


def test_default_configs_use_d17():
    for case in "ABC":
        cfg = load_config(REPO / "configs" / f"default_case{case}.yaml")
        assert cfg["kl"]["d"] == 17 and cfg["kl"]["order"] == "sorted"
        assert cfg["kl"]["sign_convention"] == "largest_abs_positive"
