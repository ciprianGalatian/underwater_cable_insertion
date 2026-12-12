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

"""Secondary metrics from finished evaluations (outputs/evaluation/<name>/episodes.csv), paired with the baseline.

    python metrics.py C1 C2 linear                one column per evaluation
    python metrics.py C1 C2 --pool C              the seeds of one option in one column
    python metrics.py C1 linear --conditions nominal/all,train/all

The metric set is fixed in advance and every metric is reported. Statistics as in stats.py: every test episode
counts once (the evaluations of a --pool group play the same test episodes, so their values are AVERAGED per
episode, and the baseline, identical in every evaluation, is taken once); the per-episode differences are averaged
(yes/no metrics) or their median taken (measured values) per test layout, and an exact sign-flip test over the 12
layouts gives p; Holm correction over the metrics of one condition. Writes outputs/evaluation/metrics.csv.
"""
import argparse
import csv
import math
import os
from pathlib import Path

OUT = Path(__file__).resolve().parent / "outputs" / ("evaluation" + "".join(
    "_" + Path(o).stem for o in os.environ.get("CABLE_TASK_OVERLAY", "").split(",") if o))   # option D study
from sim.controller import PHASES  # noqa: E402
ALIGN = PHASES.index("ALIGN")
_RNG = __import__("numpy").random.default_rng(0)


def binom_two_sided(k, n):
    """Exact two-sided p for k successes in n trials with p = 0.5."""
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def num(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def phase_idx(r):
    return PHASES.index(r["max_phase"]) if r.get("max_phase") in PHASES else -1


# (label, kind, function(row) -> value or None, "higher" / "lower" is better)
METRICS = [
    ("success", "bin", lambda r: int(r["success"]), "higher"),
    ("reached ALIGN", "bin", lambda r: int(phase_idx(r) >= ALIGN) if r.get("max_phase") else None, "higher"),
    ("ALIGN converged (not timed out)", "bin", lambda r: num(r.get("align_converged")), "higher"),
    ("plug entered the receptacle", "bin", lambda r: num(r.get("m_entered")), "higher"),
    ("seated | reached ALIGN", "bin", lambda r: int(r["success"]) if phase_idx(r) >= ALIGN else None, "higher"),
    ("arm stable", "bin", lambda r: int(r["stability_arm"] == "stable") if r.get("stability_arm") else None, "higher"),
    ("vehicle stable", "bin", lambda r: int(r["stability_vehicle"] == "stable") if r.get("stability_vehicle") else None, "higher"),
    ("offset at insert start [mm]", "num", lambda r: num(r.get("insert_lat_mm")), "lower"),
    ("tilt at insert start [deg]", "num", lambda r: num(r.get("insert_ang_deg")), "lower"),
    ("ALIGN duration [s]", "num", lambda r: num(r.get("align_time_s")), "lower"),
    ("peak socket force [N]", "num", lambda r: num(r.get("max_socket_force")), "lower"),
    ("mean tracking error [mm]", "num", lambda r: num(r.get("mean_track_err_mm")), "lower"),
]


def load(name):
    from stats import excluded_layouts           # test layouts that fail the acceptance rule (check_test_layouts.py)
    skip = excluded_layouts()
    with open(OUT / name / "episodes.csv", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r.get("layout", "") not in skip]


def pairs(rows_by_name):
    """(condition) -> list of (layout, baseline row, [residual rows of every given evaluation]) per test episode."""
    out = {}
    for name, rows in rows_by_name.items():
        for r in rows:
            e = out.setdefault((r["profile"], r["set"]), {}).setdefault(
                r["seed"], {"layout": r.get("layout", ""), "base": None, "res": []})
            if r["controller"] == "classical":
                if e["base"] is None:
                    e["base"] = r
            elif r["controller"] == "residual":
                e["res"].append(r)
    return {k: [(e["layout"], e["base"], e["res"]) for e in d.values() if e["base"] is not None and e["res"]]
            for k, d in out.items()}


def evaluate_metric(kind, fn, better, items):
    import statistics
    from stats import signflip_p
    vals = []
    for lay, b, rs in items:
        u = fn(b)
        vs = [v for v in (fn(r) for r in rs) if v is not None]
        if u is not None and vs:
            vals.append((lay, u, sum(vs) / len(vs)))
    if not vals:
        return None
    n = len(vals)
    if kind == "bin":
        vb, vr = sum(u for _, u, _ in vals) / n, sum(v for _, _, v in vals) / n
    else:
        vb, vr = statistics.median(u for _, u, _ in vals), statistics.median(v for _, _, v in vals)
    up = sum(1 for _, u, v in vals if v > u)
    down = sum(1 for _, u, v in vals if v < u)
    by = {}
    for lay, u, v in vals:
        by.setdefault(lay, []).append(v - u)
    agg = [(sum(d) / len(d)) if kind == "bin" else statistics.median(d) for d in by.values()]
    p = signflip_p(agg, _RNG)
    good = (vr > vb) if better == "higher" else (vr < vb)
    return dict(n=n, layouts=len(by), base=vb, res=vr, p=p, up=up, down=down, good=good)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [1.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def fmt(kind, v):
    return f"{100 * v:5.1f} %" if kind == "bin" else f"{v:7.2f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+", help="folders in outputs/evaluation")
    ap.add_argument("--pool", default=None, metavar="LABEL", help="pool all given evaluations into one column")
    ap.add_argument("--conditions", default=None, help="profile/set list, e.g. nominal/all,train/all")
    args = ap.parse_args()
    groups = {args.pool: args.names} if args.pool else {n: [n] for n in args.names}
    data = {g: pairs({n: load(n) for n in ns}) for g, ns in groups.items()}
    conds = sorted({c for d in data.values() for c in d})
    if args.conditions:
        sep = ";" if ";" in args.conditions else ","            # ';' when a set name contains a comma
        want = [tuple(c.split("/", 1)) for c in args.conditions.split(sep)]
        conds = [c for c in conds if c in want]
    rows_out = []
    for cond in conds:
        print(f"\n=== {cond[0]} profile, disturbances {cond[1]}")
        for g in groups:
            prs = data[g].get(cond, [])
            if not prs:
                continue
            res = [(lab, kind, evaluate_metric(kind, fn, better, prs)) for lab, kind, fn, better in METRICS]
            tested = [r for r in res if r[2] is not None]
            adj = dict(zip([r[0] for r in tested], holm([r[2]["p"] for r in tested])))
            n_lay = len({lay for lay, _, _ in prs})
            print(f"--- {g}  ({len(prs)} test episodes on {n_lay} layouts, {len(groups[g])} evaluation(s) averaged)")
            print(f"  {'metric':36s} {'baseline':>9s} {'residual':>9s}  {'better/worse':>12s}  {'p (Holm)':>9s}")
            for lab, kind, m in res:
                if m is None:
                    print(f"  {lab:36s}  (not recorded in this evaluation)")
                    continue
                ph = adj.get(lab, m["p"])
                flag = "  *" if ph < 0.05 and m["good"] else ("  (worse)" if ph < 0.05 else "")
                bw = f"{m['up']}/{m['down']}" if METRICS[[x[0] for x in METRICS].index(lab)][3] == "higher" \
                    else f"{m['down']}/{m['up']}"
                print(f"  {lab:36s} {fmt(kind, m['base']):>9s} {fmt(kind, m['res']):>9s}  {bw:>12s}  {ph:9.4f}{flag}")
                rows_out.append(dict(profile=cond[0], set=cond[1], controller=g, metric=lab, n=m["n"],
                                     baseline=m["base"], residual=m["res"], p=m["p"], p_holm=ph))
    with open(OUT / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]) if rows_out else ["metric"])
        w.writeheader()
        w.writerows(rows_out)
    print(f"\n(* = better than the baseline with Holm-corrected p < 0.05 (exact test over layouts); 'better/worse' counts test episodes;"
          f" values are rates or medians)  -> {OUT / 'metrics.csv'}")


if __name__ == "__main__":
    main()
