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

"""Summary of the ablation study (commands in README.md): tables + figures from outputs/evaluation.

    python ablation_report.py                     -> text tables, outputs/evaluation/ablation_summary.csv,
                                                     outputs/ablation_speed_sweep.png, outputs/ablation_robustness.png,
                                                     outputs/ablation_sideways_error.png
    python ablation_report.py --seeds Narrow1,Narrow2      both seeds averaged (default: the best one on validation)

Every ablated policy plays the same test episodes as the full policy and the baseline. By default the report uses
the seed that was best on VALIDATION (pick_seed); with --seeds both seeds are averaged per test episode; differences are paired per episode, averaged per test layout, and tested
with the exact sign-flip test over the 12 test layouts (stats.py). 'Holm' corrects over all ablations of a table.
"""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ablation import all_ablations
from stats import OUT, holm, layout_ci, load, signflip_p

SEEDS = ["Narrow1", "Narrow2"]
GROUPS = [("outputs", ["nopos", "noaxial", "nolat", "onlylat", "noyaw", "notime", "nostiff"]),
          ("phases", ["only_pre", "only_ins", "skip_pregrasp", "skip_descend", "skip_close", "skip_lift",
                      "skip_transfer", "skip_align", "skip_insert", "skip_hold"]),
          ("size", ["scale050", "scale075", "scale125", "scale150"]),
          ("noise", ["noise_train", "noise005", "noise020"]),
          ("inputs", ["blind_inrec", "blind_wrench", "blind_hist", "blind_track", "blind_rel", "blind_arm",
                      "blind_prev"])]


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def series(names, cond, col="success"):
    """{seed: value averaged over the given evaluations} for one condition, plus the rows (for failures)."""
    runs = [load(n, "residual") for n in names]
    if any(r is None for r in runs):
        return None, []
    keys = set.intersection(*[{k for k in r if k[:2] == cond} for r in runs])
    if not keys:
        return None, []
    out = {k[2]: float(np.nanmean([fnum(r[k][col]) for r in runs])) for k in keys}
    return out, [r[k] for r in runs for k in keys]


def baseline(cond, col="success"):
    for n in SEEDS:
        b = load(n, "classical")
        if b:
            keys = [k for k in b if k[:2] == cond]
            if keys:
                return {k[2]: fnum(b[k][col]) for k in keys}, {k[2]: b[k].get("layout", "") for k in keys}
    return None, None


def paired(x, y, lay, rng):
    ks = sorted(set(x) & set(y))
    d = defaultdict(list)
    for k in ks:
        d[lay.get(k, str(k % 12))].append(x[k] - y[k])
    dl = [float(np.mean(v)) for v in d.values()]
    return 100 * float(np.mean([x[k] - y[k] for k in ks])), signflip_p(dl, rng), len(ks)


def rate(x, lay, rng):
    g = defaultdict(list)
    for k, v in x.items():
        g[lay.get(k, str(k % 12))].append(v)
    lo, hi = layout_ci(list(g.values()), rng)
    return 100 * float(np.mean(list(x.values()))), 100 * lo, 100 * hi


def top_fail(rows):
    c = Counter(r["failure_reason"].split(":")[-1] for r in rows if r.get("failure_reason"))
    return ", ".join(f"{k} {v}" for k, v in c.most_common(2))


def ablation_table(cond, rng, csv_rows):
    base, lay = baseline(cond)
    full, frows = series(SEEDS, cond)
    if base is None or full is None:
        print(f"\n(no results for {cond[0]} / {cond[1]})")
        return {}
    flat, _ = series(SEEDS, cond, "insert_lat_mm")
    fr, flo, fhi = rate(full, lay, rng)
    br, blo, bhi = rate(base, lay, rng)
    print(f"\n=== {cond[0]} profile, disturbances {cond[1]}  ({len(full)} test episodes, 12 layouts; "
          f"{' and '.join(SEEDS)}{' averaged per episode' if len(SEEDS) > 1 else ''})")
    print(f"  baseline                {br:5.1f} % [{blo:3.0f},{bhi:3.0f}]")
    one = [series([s], cond)[0] for s in SEEDS]
    print(f"  full residual           {fr:5.1f} % [{flo:3.0f},{fhi:3.0f}]   seeds "
          + " / ".join(f"{100 * np.mean(list(o.values())):.0f}" for o in one if o)
          + f"   sideways at insert {np.nanmedian(list(flat.values())):.2f} mm   {top_fail(frows)}")
    print(f"  {'ablation':16s} {'success [CI]':>17s} {'seeds':>9s} {'vs full':>8s} {'p':>7s} {'Holm':>6s} "
          f"{'vs base':>8s} {'p':>7s} {'side mm':>8s}   main failures")
    deltas = {}
    for gname, abls in GROUPS:
        res = []
        for a in abls:
            names = [f"{s}@{a}" for s in SEEDS]
            x, rows = series(names, cond)
            if x is None:
                continue
            r, lo, hi = rate(x, lay, rng)
            dfull, pfull, _ = paired(x, full, lay, rng)
            dbase, pbase, _ = paired(x, base, lay, rng)
            seeds = [series([n], cond)[0] for n in names]
            side, _ = series(names, cond, "insert_lat_mm")
            res.append((a, r, lo, hi, seeds, dfull, pfull, dbase, pbase, np.nanmedian(list(side.values())),
                        top_fail(rows)))
        if not res:
            continue
        adj = holm(np.array([t[6] for t in res]))
        print(f"  -- {gname}")
        for (a, r, lo, hi, seeds, dfull, pfull, dbase, pbase, side, fails), h in zip(res, adj):
            flag = " *" if h < 0.05 else ""
            sd = "/".join(f"{100 * np.mean(list(o.values())):.0f}" for o in seeds if o)
            print(f"  {a:16s} {r:5.1f} % [{lo:3.0f},{hi:3.0f}] {sd:>9s} {dfull:+8.1f} {pfull:7.4f} {h:6.4f}{flag:2s}"
                  f"{dbase:+7.1f} {pbase:7.4f} {side:8.2f}   {fails}")
            deltas[a] = (dfull, h, [100 * np.mean(list(o.values())) - 100 * np.mean(list(series([s], cond)[0].values()))
                                    for o, s in zip(seeds, SEEDS) if o])
            csv_rows.append({"profile": cond[0], "set": cond[1], "group": gname, "ablation": a,
                             "success_pct": round(r, 1), "ci_lo": round(lo, 1), "ci_hi": round(hi, 1),
                             "seeds_pct": sd, "diff_vs_full_pp": round(dfull, 1), "p_vs_full": round(pfull, 5),
                             "holm_vs_full": round(h, 5), "diff_vs_baseline_pp": round(dbase, 1),
                             "p_vs_baseline": round(pbase, 5), "sideways_at_insert_mm_median": round(side, 2),
                             "main_failures": fails})
    return deltas


SPEED = {"narrow_v10": (0.05, 0.15), "narrow_v20": (0.15, 0.25), "narrow_v30": (0.25, 0.35),
         "narrow_v40": (0.35, 0.45), "narrow_v50": (0.45, 0.55), "narrow_v58": (0.55, 0.60)}
# robustness conditions: (profile, disturbance set) -> label in the table, label in the figure
ROBUST = [(("narrow", "none"), "calm water (0 m/s)", "calm\nwater"),
          (("narrow", "steady_current"), "0.30-0.50 m/s (trained)", "current\n(trained)"),
          (("narrow_turb", "steady_current"), "0.30-0.50 m/s + gusts (turbulence)", "+ gusts"),
          (("narrow", "steady_current,orbital_waves"), "0.30-0.50 m/s + nominal waves", "+ waves"),
          (("narrow_place", "steady_current"), "0.30-0.50 m/s + placement/hardware (train ranges)",
           "+ placement\n& hardware"),
          (("narrow_ood", "steady_current"), "0.30-0.50 m/s + OOD placement/hardware", "+ OOD\nplacement"),
          (("narrow_ood_hard", "steady_current"), "0.30-0.50 m/s + OOD-hard placement/hardware",
           "+ OOD-hard\nplacement"),
          (("narrow", "all"), "0.30-0.50 m/s + all other disturbances", "+ all other\ndisturbances")]


def sweep(rng, csv_rows):
    """Success (and the sideways error at the insertion start) of the full residual and the baseline by current
    speed and in the robustness / out-of-distribution conditions."""
    conds = [(("narrow", "none"), 0.0)] + [((p, "steady_current"), (lo + hi) / 2) for p, (lo, hi) in SPEED.items()]
    print("\n=== generalisation and robustness (full residual; trained on 0.30-0.50 m/s, nominal placement)")
    print(f"  {'condition':50s} {'baseline':>9s} {'residual':>9s} {'seeds':>9s} {'res-base':>9s} {'p':>7s}"
          f" {'side mm base/res':>17s}")
    pts = defaultdict(list)
    done = set()
    for cond, v in conds + [(c, None) for c, _, _ in ROBUST]:
        if cond in done:
            continue
        done.add(cond)
        base, lay = baseline(cond)
        full, _ = series(SEEDS, cond)
        if base is None or full is None:
            continue
        d, p, _ = paired(full, base, lay, rng)
        sd = "/".join(f"{100 * np.mean(list(series([s], cond)[0].values())):.0f}" for s in SEEDS
                      if series([s], cond)[0])
        label = next((t for c, t, _ in ROBUST if c == cond), f"{cond[0]} ({cond[1]})")
        if cond[0] in SPEED:
            lo, hi = SPEED[cond[0]]
            label = f"{lo:.2f}-{hi:.2f} m/s" + (" (inside training range)" if 0.30 <= lo and hi <= 0.50 else "")
        b = 100 * np.mean(list(base.values()))
        f = 100 * np.mean(list(full.values()))
        bl, _ = baseline(cond, "insert_lat_mm")
        fl, _ = series(SEEDS, cond, "insert_lat_mm")
        bmed = float(np.nanmedian(list(bl.values()))) if bl else float("nan")
        fmed = float(np.nanmedian(list(fl.values()))) if fl else float("nan")
        print(f"  {label:50s} {b:8.1f}% {f:8.1f}% {sd:>9s} {d:+9.1f} {p:7.4f} {bmed:8.2f} / {fmed:5.2f}")
        csv_rows.append({"profile": cond[0], "set": cond[1], "group": "generalisation", "ablation": "full",
                         "success_pct": round(f, 1), "seeds_pct": sd, "diff_vs_baseline_pp": round(d, 1),
                         "p_vs_baseline": round(p, 5), "baseline_pct": round(b, 1),
                         "sideways_at_insert_mm_median": round(fmed, 2), "baseline_sideways_mm_median": round(bmed, 2)})
        fig_label = next((g for c, _, g in ROBUST if c == cond), None)
        if fig_label:
            pts["robust"].append((fig_label, b, f))
        if v is not None:
            pts["speed"].append(v)
            pts["baseline"].append(b)
            pts["residual"].append(f)
            pts["base_mm"].append(bmed)
            pts["res_mm"].append(fmed)
    return pts


def figures(pts):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing: no figures")
        return
    who = f"learned residual ({SEEDS[0]})" if len(SEEDS) == 1 else f"learned residual ({len(SEEDS)} seeds)"

    def clean(ax):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    if pts.get("speed"):                                      # 1: success by current speed
        o = np.argsort(pts["speed"])
        sp = np.array(pts["speed"])[o]
        for key_b, key_r, ylab, fname, ylim in (
                ("baseline", "residual", "success (%)", "ablation_speed_sweep.png", (0, 102)),
                ("base_mm", "res_mm", "sideways error at insertion start (mm, median)",
                 "ablation_sideways_error.png", None)):
            fig, ax = plt.subplots(figsize=(6, 3.8))
            ax.axvspan(0.30, 0.50, color="#e8eef7", label="trained speeds")
            ax.plot(sp, np.array(pts[key_b])[o], color="#555555", ls="--", lw=2, marker="o", ms=4, label="baseline")
            ax.plot(sp, np.array(pts[key_r])[o], color="#2a6fdb", ls="-", lw=2, marker="o", ms=4, label=who)
            ax.set_xlabel("steady current speed (m/s)")
            ax.set_ylabel(ylab)
            if ylim:
                ax.set_ylim(*ylim)
                ax.legend(fontsize=8, frameon=False, loc="lower left")
            else:
                ax.set_ylim(bottom=0)
                ax.legend(fontsize=8, frameon=False, loc="upper left")
                ax.set_title("Plug tip sideways off the receptacle axis when the insertion starts", fontsize=9)
            ax.grid(alpha=0.3, lw=0.5)
            clean(ax)
            fig.tight_layout()
            fig.savefig(OUT.parent / fname, dpi=150)
            print(f"wrote {OUT.parent / fname}")
    if pts.get("robust"):                                     # 2: robustness, baseline -> residual per condition
        got = {lb: (b, f) for lb, b, f in pts["robust"]}
        labels = [g for _, _, g in ROBUST if g in got]
        x = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(1.05 * len(labels) + 1.6, 3.9))
        if "current\n(trained)" in labels and labels[-1] != "current\n(trained)":
            s0 = labels.index("current\n(trained)") + 0.5
            ax.axvspan(s0, len(labels) - 0.5, color="#f3f5f8", zorder=0)
            ax.text(len(labels) - 0.55, 101, "never trained on", ha="right", va="top", fontsize=7, color="#777777")
        for xi, lb in zip(x, labels):
            b, f = got[lb]
            ax.plot([xi, xi], [b, f], color="#b8c2cc", lw=2, zorder=1)
            ax.plot(xi, b, "s", color="#555555", ms=7, zorder=2)
            ax.plot(xi, f, "o", color="#2a6fdb", ms=8, zorder=3)
            ax.text(xi + 0.13, f, f"{f:.0f}", va="center", ha="left", fontsize=8, color="#2a6fdb")
            ax.text(xi - 0.13, b, f"{b:.0f}", va="center", ha="right", fontsize=8, color="#555555")
        ax.plot([], [], "s", color="#555555", label="baseline")
        ax.plot([], [], "o", color="#2a6fdb", label=who)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_xlim(-0.6, len(labels) - 0.4)
        ax.set_ylabel("success (%)")
        ax.set_ylim(0, 102)
        ax.legend(fontsize=8, frameon=False, loc="lower left")
        ax.grid(axis="y", alpha=0.3, lw=0.5)
        clean(ax)
        ax.set_title("Robustness on the test layouts", fontsize=10)
        fig.tight_layout()
        fig.savefig(OUT.parent / "ablation_robustness.png", dpi=150)
        print(f"wrote {OUT.parent / 'ablation_robustness.png'}")


def pick_seed(cands=("Narrow1", "Narrow2")):
    """The seed whose best.zip scored highest on VALIDATION (success with the current + in calm water; a tie is
    broken by the smaller sideways error). Decided on validation only, never on the test results."""
    best, lines = None, []
    for s in cands:
        f = Path(__file__).resolve().parent / "models" / s / "validation.csv"
        if not f.exists():
            continue
        with open(f, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            continue
        score = lambda r: fnum(r["policy_success"]) + (fnum(r.get("policy_calm")) if r.get("policy_calm") else 0.0)
        top = max(score(r) for r in rows)
        r = next(r for r in rows if score(r) == top)          # best.zip is saved at the first validation with it
        lat = fnum(r.get("policy_lat_mm"))
        key = (top, -lat if lat == lat else 0.0)
        lines.append(f"{s}: best.zip at {int(float(r['steps']))} steps, validation success {100 * fnum(r['policy_success']):.0f} %"
                     + (f" with the current, {100 * fnum(r['policy_calm']):.0f} % calm" if r.get("policy_calm") else "")
                     + (f", sideways at insert {lat:.2f} mm" if lat == lat else ""))
        if best is None or key > best[0]:
            best = (key, s)
    return (best[1] if best else cands[0]), lines


def main():
    global SEEDS
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default=None,
                    help="e.g. Narrow1,Narrow2 (both, averaged per test episode); default: the best seed on validation")
    a = ap.parse_args()
    if a.seeds:
        SEEDS = a.seeds.split(",")
        print(f"Residual policies in this report: {', '.join(SEEDS)} (averaged per test episode)")
    else:
        s, lines = pick_seed()
        SEEDS = [s]
        print(f"Residual policy in this report: {s} - chosen on VALIDATION, before looking at the test:")
        for ln in lines:
            print("  " + ln)
        print("  rule: highest validation score of best.zip (current + calm); tie -> smaller sideways error")
    rng = np.random.default_rng(0)
    rows = []
    ablation_table(("narrow", "steady_current"), rng, rows)
    ablation_table(("narrow", "none"), rng, rows)
    pts = sweep(rng, rows)
    if rows:
        f = OUT / "ablation_summary.csv"
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(f, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys, restval="")
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {f}")
    figures(pts)
    print("\n(vs full / vs base: paired difference in percentage points; p: exact sign-flip test over the test "
          "layouts; Holm over the ablations of one group; * = Holm p < 0.05; side mm: median sideways error of the "
          "plug tip at the start of the insertion, over the episodes that reached it)")


if __name__ == "__main__":
    main()
