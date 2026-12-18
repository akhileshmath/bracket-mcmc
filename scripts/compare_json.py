"""Compare a reproduced pilot JSON with the saved pilot JSON, key by key.

Usage: python compare_json.py OLD.json NEW.json
Prints a table and returns rows as JSON on the last line (prefixed 'ROWS ').
Classification on relative difference |new-old|/|old| (abs diff if old == 0):
  match <= 1e-10, close <= 1e-6, else DIFFERENT. Non-numeric: match iff equal.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
import json
import math
import sys


def flatten(x, prefix=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flatten(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flatten(v, f"{prefix}[{i}]")
    else:
        yield prefix, x


def classify(old, new):
    num = (int, float)
    if isinstance(old, bool) or isinstance(new, bool) or old is None or new is None \
            or not isinstance(old, num) or not isinstance(new, num):
        return None, None, ("match" if old == new else "DIFFERENT")
    a = abs(new - old)
    r = a / abs(old) if old != 0 else a
    if r <= 1e-10:
        c = "match"
    elif r <= 1e-6:
        c = "close"
    else:
        c = "DIFFERENT"
    return a, r, c


def compare(old, new):
    o, n = dict(flatten(old)), dict(flatten(new))
    rows = []
    for k in list(o) + [k for k in n if k not in o]:
        ov, nv = o.get(k, "<missing>"), n.get(k, "<missing>")
        a, r, c = classify(ov, nv)
        rows.append(dict(key=k, old=ov, new=nv, abs_diff=a, rel_diff=r, status=c,
                         timing=k.endswith(".ms") or k == "ms"))
    return rows


def fmt(v):
    if isinstance(v, float):
        return f"{v:.10g}" if math.isfinite(v) else str(v)
    return str(v)


if __name__ == "__main__":
    old = json.load(open(sys.argv[1]))
    new = json.loads(open(sys.argv[2]).read())
    rows = compare(old, new)
    print(f"{'key':28s} {'old':>20s} {'new':>20s} {'abs diff':>11s} {'rel diff':>11s}  status")
    for r in rows:
        print(f"{r['key']:28s} {fmt(r['old']):>20s} {fmt(r['new']):>20s} "
              f"{fmt(r['abs_diff']) if r['abs_diff'] is not None else '-':>11s} "
              f"{fmt(r['rel_diff']) if r['rel_diff'] is not None else '-':>11s}  "
              f"{r['status']}{' (timing)' if r['timing'] else ''}")
    print("ROWS " + json.dumps(rows))
