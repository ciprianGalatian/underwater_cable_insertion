# Copyright 2026 Ciprian Dumitrache
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Corrected paired statistics on the test episodes (replaces the pooled p-values of compare.py / metrics.py --pool).

The seeds of one option play the SAME test episodes, so pooling them into one test counts every test episode twice
(and a single reference run, e.g. the linear correction, twice as well). Here the runs of an option are first
AVERAGED per test episode (profile, disturbance set, seed); the option is then compared with a reference episode by
episode:
  p_ep      sign-flip permutation test over the test episodes (exact when few differ, else 200000 random flips)
  p_layout  exact sign-flip test over the 12 test layouts (differences averaged per layout first). This also covers
            conditions whose episodes repeat within a layout (calm water on the nominal profile is deterministic,
            so its 48 episodes are 12 distinct ones). p_layout is the one to report; Holm over the conditions of one
            comparison is applied to it.
Per-run success rates are printed too, so the direction can be checked seed by seed.

  python stats.py C1_200k,C2_200k                 option against the baseline of the same evaluation
  python stats.py C1_200k,C2_200k C1,C2           option against another option (or 'linear')
  python stats.py --all                           the standard comparisons for every evaluated option
"""
from __future__ import annotations
import argparse
import csv
import json
import itertools
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "outputs" / "evaluation"
METRICS = {"success": "success", "entered": "m_entered"}


def excluded_layouts():
    """Test layouts that fail the acceptance rule with the current code (check_test_layouts.py); their episodes
    are left out of every comparison."""
    f = Path(__file__).resolve().parent / "config" / "layouts" / "test" / "excluded.json"
    if not f.exists():
        return {}
    try:
        return dict(json.loads(f.read_text(encoding="utf-8")).get("excluded") or {})
    except (ValueError, OSError):
        return {}


_NOTED = []


def load(name, controller):
    f = OUT / name / "episodes.csv"
    if not f.exists():
        return None
    out = {}
    skip = excluded_layouts()
    if skip and not _NOTED:
        _NOTED.append(1)
        print(f"(test layouts left out - the baseline fails them in calm water with the current code: "
              f"{', '.join(sorted(skip))}; see check_test_layouts.py)")
    with open(f, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["controller"] != controller or r.get("layout", "") in skip:
                continue
            out[(r["profile"], r["set"], int(r["seed"]))] = r
    return out


def side(spec):
    """'C1,C2' -> averaged residual rows; 'baseline:C1' -> the classical rows of that evaluation."""
    if spec.startswith("baseline:"):
        runs = [load(n, "classical") for n in spec.split(":", 1)[1].split(",")]
    else:
        runs = [load(n, "residual") for n in spec.split(",")]
    if any(r is None for r in runs):
        return None
    return runs


def value(r, col):
    v = r.get(col, "")
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def signflip_p(d, rng, n_mc=200000):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    obs = abs(d.sum())
    nz = d[d != 0]
    if len(nz) == 0:
        return 1.0
    if len(nz) <= 18:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=len(nz))))
        stats = np.abs(signs @ nz)
        return float(np.mean(stats >= obs - 1e-12))
    signs = rng.choice((-1.0, 1.0), size=(n_mc, len(nz)))
    stats = np.abs(signs @ nz)
    return float((np.sum(stats >= obs - 1e-12) + 1) / (n_mc + 1))


def layout_ci(groups, rng, n_boot=4000, level=0.95):
    """groups: per-layout lists of per-episode values -> bootstrap CI of the mean over episodes, resampling whole
    layouts (with only 12 layouts this interval is somewhat too narrow; p_layout is the exact test)."""
    sums = np.array([np.nansum(g) for g in groups], float)
    cnt = np.array([np.sum(np.isfinite(np.asarray(g, float))) for g in groups], float)
    idx = rng.integers(0, len(groups), size=(n_boot, len(groups)))
    m = sums[idx].sum(1) / np.maximum(cnt[idx].sum(1), 1)
    lo, hi = np.quantile(m, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def compare(xspec, yspec, rng, metric="success", conditions=None):
    X = side(xspec)
    first = xspec.split(",")[0]
    Y = side(yspec if yspec else f"baseline:{first}")
    yname = yspec or "baseline"
    if X is None or Y is None:
        print(f"\n### {xspec} vs {yname}: not evaluated yet (missing episodes.csv)")
        return
    col = METRICS[metric]
    keys = set.intersection(*[set(r) for r in X + Y])
    conds = sorted({k[:2] for k in keys})
    if conditions:                         # only these (profile, set) conditions, e.g. the narrowed task
        conds = [c for c in conds if c in conditions]
    print(f"\n### {xspec}  vs  {yname}   ({metric}; runs averaged per test episode; p_layout = exact test over layouts)")
    print(f"  {'condition':16s} {'eps':>4s} {'lay':>4s} {'x % [CI]':>15s} {'y % [CI]':>15s} {'diff [CI]':>18s}   "
          f"{'p_ep':>7s} {'p_layout':>8s} {'Holm':>7s}   per run (x)")
    lines, praw = [], []
    for cond in conds:
        ks = sorted(k for k in keys if k[:2] == cond)
        xv = np.array([[value(run[k], col) for k in ks] for run in X])
        yv = np.array([[value(run[k], col) for k in ks] for run in Y])
        xm, ym = np.nanmean(xv, axis=0), np.nanmean(yv, axis=0)
        d = xm - ym
        lay = defaultdict(list)
        for k, di in zip(ks, d):
            lay[X[0][k].get("layout", str(k[2] % 12))].append(di)
        dl = [float(np.nanmean(v)) for v in lay.values()]
        p_ep, p_l = signflip_p(d, rng), signflip_p(dl, rng)
        per_run = " ".join(f"{100 * np.nanmean(r):.0f}" for r in xv)
        gx, gy = defaultdict(list), defaultdict(list)
        for k, a, b in zip(ks, xm, ym):
            L = X[0][k].get("layout", str(k[2] % 12))
            gx[L].append(a)
            gy[L].append(b)
        cx, cy = layout_ci(list(gx.values()), rng), layout_ci(list(gy.values()), rng)
        cd = layout_ci(list(lay.values()), rng)
        lines.append((cond, len(ks), len(lay), 100 * np.nanmean(xm), 100 * np.nanmean(ym), 100 * np.nanmean(d),
                      p_ep, p_l, per_run, cx, cy, cd))
        praw.append(p_l)
    adj = holm(np.array(praw)) if praw else []
    for (cond, n, nl, x, y, df, p_ep, p_l, per_run, cx, cy, cd), h in zip(lines, adj):
        flag = " *" if h < 0.05 and df > 0 else (" (worse)" if h < 0.05 and df < 0 else "")
        ci = lambda c: f"[{100 * c[0]:.0f},{100 * c[1]:.0f}]"
        print(f"  {cond[0] + ' ' + cond[1]:16s} {n:4d} {nl:4d} {x:6.1f} {ci(cx):>8s} {y:6.1f} {ci(cy):>8s} "
              f"{df:+6.1f} {ci(cd):>11s}   {p_ep:7.4f} {p_l:8.4f} {h:7.4f}   {per_run}{flag}")


STANDARD = [("Narrow1,Narrow2", None), ("Narrow1,Narrow2", "linear"), ("Final1,Final2", None), ("Final1,Final2", "linear"), ("Final1,Final2", "CmemN1,CmemN2"),
            ("CmemN1,CmemN2", None), ("CmemN1,CmemN2", "linear"), ("Cmem1,Cmem2", None), ("linear", None), ("A1,A2", None), ("B1,B2", None), ("C1,C2", None),
            ("C1_200k,C2_200k", None), ("Cplus1,Cplus2", None),
            ("Cmem1,Cmem2", "linear"), ("Cmem1,Cmem2", "C1_200k,C2_200k"), ("Cmem1,Cmem2", "A1,A2"),
            ("C1_200k,C2_200k", "C1,C2"), ("C1_200k,C2_200k", "linear")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("x", nargs="?")
    ap.add_argument("y", nargs="?", help="reference runs (default: the baseline of the same evaluation)")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--metric", default="success", choices=sorted(METRICS))
    ap.add_argument("--conditions", default=None, help="profile/set list, e.g. narrow/steady_current,narrow/none (';' between them if a set has a comma)")
    a = ap.parse_args()
    if os.environ.get("CABLE_TASK_OVERLAY"):
        print("note: CABLE_TASK_OVERLAY is set but ignored here; this reads outputs/evaluation")
    rng = np.random.default_rng(0)
    jobs = STANDARD if a.all else [(a.x, a.y)]
    sep = ";" if a.conditions and ";" in a.conditions else ","     # ';' when a set name contains a comma
    conds = [tuple(c.split("/", 1)) for c in a.conditions.split(sep)] if a.conditions else None
    for x, y in jobs:
        compare(x, y, rng, a.metric, conds)
    print("\n(* / (worse): Holm-corrected p_layout < 0.05; diff in percentage points; [CI] = 95 % bootstrap over layouts;"
          " 'per run' = success of each run)")


if __name__ == "__main__":
    main()
