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

"""Compare the baseline with baseline + residual on the same seeds and layouts.

    python evaluate.py                                                    baseline only, test layouts
    python evaluate.py --model models/p1/best.zip                         baseline vs one residual
    python evaluate.py --model models/p1/best.zip models/p2/best.zip linear --workers 30
    python evaluate.py --model models/ars1/best.npz linear --workers 36    an ARS policy (models/ars1 -> "ars1")
    python evaluate.py --compare p1 p2 p3                                 seeds of one option, averaged per test episode

Ablations of a trained residual (ablation.py, no retraining): models/p1/best.zip@notime etc. -> "p1@notime".
Several models are evaluated against one baseline run. `linear` (or linear:K) is the hand-written
correction "minus K times the observed sideways error" (K = 1), the strong non-learned comparison.
Each model writes outputs/evaluation/<name>/episodes.csv (baseline rows + its own rows); the name is the
model's folder (p1), or folder_stem for files other than best.zip (p1_final). The comparison pairs the
episodes of the two controllers seed by seed and reports success, an exact test over the test layouts,
stability and failures.
"""
import argparse
import csv
import hashlib
import os
import json
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

from sim.config import ROOT
from sim.episodes import episode_row, failures, make_env, run_episode, summary, wilson

OUT = (ROOT / "outputs" / ("evaluation" + "".join("_" + Path(o).stem for o in os.environ.get("CABLE_TASK_OVERLAY", "").split(",") if o)))


def mcnemar(only_base: int, only_res: int) -> float:
    """Exact two-sided McNemar p-value from the discordant pairs."""
    n = only_base + only_res
    if n == 0:
        return 1.0
    k = min(only_base, only_res)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def compare(names):
    """Summary of finished evaluations. Several names (the seeds of one option) play the same test episodes, so the
    residual is AVERAGED per test episode and the baseline (identical in every evaluation) taken once. Intervals
    resample whole test layouts; the p-value is the exact sign-flip test over layouts (as stats.py)."""
    import numpy as np
    from stats import layout_ci, signflip_p
    rng = np.random.default_rng(0)
    data = {}
    for name in names:
        with open(OUT / name / "episodes.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r["success"] = int(r["success"])
                e = data.setdefault((r["profile"], r["set"]), {}).setdefault(int(r["seed"]), {"base": None, "res": []})
                if r["controller"] == "classical":
                    e["base"] = e["base"] or r
                else:
                    e["res"].append(r)
    for (profile, dset), eps in data.items():
        keys = sorted(k for k, e in eps.items() if e["base"] is not None)
        has_res = any(eps[k]["res"] for k in keys)
        if has_res:
            keys = [k for k in keys if eps[k]["res"]]
        lay = [eps[k]["base"].get("layout") or str(k % 12) for k in keys]
        print(f"\n{profile} profile, disturbances {dset}  ({len(keys)} test episodes on {len(set(lay))} layouts"
              + (f", {len(names)} evaluations averaged per episode" if len(names) > 1 else "") + ")")
        b = np.array([eps[k]["base"]["success"] for k in keys], float)
        series = [("baseline", b, [eps[k]["base"] for k in keys])]
        if has_res:
            r = np.array([np.mean([x["success"] for x in eps[k]["res"]]) for k in keys])
            series.append(("residual", r, [x for k in keys for x in eps[k]["res"]]))
        for label, v, rows in series:
            groups = {}
            for L, x in zip(lay, v):
                groups.setdefault(L, []).append(x)
            lo, hi = layout_ci(list(groups.values()), rng)
            ua = sum(e["stability_arm"] == "unstable" for e in rows)
            uv = sum(e["stability_vehicle"] == "unstable" for e in rows)
            cnt = f"{int(v.sum()):3d}/{len(v)} = " if len(names) == 1 or label == "baseline" else ""
            print(f"  {label:9s} {cnt}{100 * v.mean():5.1f} %  (CI {100 * lo:.0f}-{100 * hi:.0f} %, layouts)  "
                  f"unstable arm {ua}, vehicle {uv}   {failures(rows, 3)}")
        if has_res:
            d = r - b
            by = {}
            for L, x in zip(lay, d):
                by.setdefault(L, []).append(x)
            p = signflip_p([float(np.mean(x)) for x in by.values()], rng)
            print(f"  baseline better on {int(np.sum(d < 0))}, residual better on {int(np.sum(d > 0))} test episodes; "
                  f"exact test over {len(by)} layouts p = {p:.3g}")


class LinearCorrection:
    """Hand-written residual: move by minus K times the observed sideways error of the plug tip
    (receptacle frame, as the residual's own action), clipped to the residual bounds."""
    def __init__(self, k=1.0):
        from sim.controller import PHASES
        from sim.config import load_task
        from sim.env import OBS_IN_REC
        self.k, self.i0 = k, OBS_IN_REC            # start of in_rec (tip / 0.05) in the observation
        # the same physical correction (gain, +-1.5 cm clip) whatever the residual's action range in the config
        self.s = 0.015 / float(load_task().get("residual", {}).get("scale_pos", 0.015))

    def predict(self, obs, deterministic=True):
        import numpy as np
        from sim.controller import PHASES
        a = np.zeros(4, np.float32)
        if max(obs[PHASES.index(p)] for p in ("ALIGN", "INSERT", "HOLD")) > 0.5:   # same phases in every config
            a[1:3] = np.clip(-self.k * obs[self.i0 + 1:self.i0 + 3] * 0.05 / 0.015, -1, 1) * self.s
        return a, None


def model_name(m: str) -> str:
    m, _, abl = m.partition("@")                      # an evaluation-time ablation (ablation.py)
    if abl:
        return model_name(m) + "@" + abl
    if m.startswith("linear"):
        return "linear" if m == "linear" else "linear_" + m.split(":")[1]
    p = Path(m)
    return p.parent.name if p.stem == "best" else f"{p.parent.name}_{p.stem}"


def run_group(job):
    """Some seeds of one (disturbance set, profile, controller) in one process."""
    pol = None
    if job["controller"] == "residual":
        src, _, abl = job["model"].partition("@")
        if src.startswith("linear"):
            pol = LinearCorrection(float(src.split(":")[1]) if ":" in src else 1.0)
        else:
            from ars import load_policy             # exported TD3 actor or ARS matrix: no torch in the workers
            pol = load_policy(src)
        if abl:
            from ablation import Ablated
            pol = Ablated(pol, abl, seed=min(job["seeds"]))
    env = make_env(job["scene"], job["layouts"], randomization=job["profile"], residual=pol is not None,
                   estimator=job["estimator"], disturbances=job["set"], max_loaded=1)
    # seeds grouped by layout (seed % number of layouts), so only one layout is in memory at a time
    n = len(getattr(env, "paths", [0]))
    rows = [episode_row(seed, run_episode(env, seed, pol), env, job["controller"], profile=job["profile"],
                        set=job["set"]) for seed in sorted(job["seeds"], key=lambda s: (s % n, s))]
    env.close()
    for r in rows:
        r["model"] = job["name"]
    return sorted(rows, key=lambda r: r["seed"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", default=None, help="trained residuals (TD3 .zip, ARS .npz) and/or linear[:K]")
    ap.add_argument("--episodes", type=int, default=36)
    ap.add_argument("--profiles", default="nominal,train,ood")
    ap.add_argument("--disturbances", default="none;all", help="';'-separated sets")
    ap.add_argument("--layouts", default="test", help="layout pool (none = reference scene)")
    ap.add_argument("--scene", default=None, help="one scene instead of a layout pool")
    ap.add_argument("--estimator", default=None)
    ap.add_argument("--seed", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=1, help="parallel processes (each runs one layout of one condition)")
    ap.add_argument("--fresh", action="store_true", help="ignore the saved jobs and run everything again")
    ap.add_argument("--compare", nargs="+", default=None, metavar="NAME", help="only compare finished evaluations")
    args = ap.parse_args()
    if args.compare:
        compare(args.compare)
        return

    from sim.layouts import pool
    layouts = None if args.scene or args.layouts == "none" else args.layouts
    global OUT
    if layouts and layouts != "test":         # results on other pools (e.g. val) never mix with the test results
        OUT = OUT.with_name(OUT.name + "_" + layouts)
    models = args.model or []
    names = [model_name(m) for m in models]
    seeds = list(range(args.seed, args.seed + args.episodes))
    n = len(pool(layouts)) if layouts else 1
    chunks = [[s for s in seeds if s % n == i] for i in range(n)]       # one chunk = one layout
    actors = []
    for nm, m in zip(names, models):
        src, _, abl = m.partition("@")
        tail = f"@{abl}" if abl else ""
        if src.startswith("linear") or src.endswith(".npz"):
            actors.append(m)                       # linear correction, or an ARS policy (already numpy)
            continue
        from stable_baselines3 import TD3
        from train import export_actor
        bnm = model_name(src)                      # ablations share the export of the full model
        (OUT / bnm).mkdir(parents=True, exist_ok=True)
        npz = OUT / bnm / "actor.npz"
        if not npz.exists() or npz.stat().st_mtime < Path(src).stat().st_mtime:
            export_actor(TD3.load(src, device="cpu"), str(npz))
        actors.append(str(npz) + tail)
    ctrls = [("baseline", "classical", None)] + [(nm, "residual", a) for nm, a in zip(names, actors)]
    jobs = [{"set": d.strip(), "profile": p, "controller": c, "model": m, "name": nm, "scene": args.scene,
             "layouts": layouts, "estimator": args.estimator, "seeds": ch}
            for d in args.disturbances.split(";") for p in args.profiles.split(",")
            for nm, c, m in ctrls for ch in chunks if ch]
    print(f"{len(jobs)} jobs ({len(seeds)} episodes x {len(jobs) // max(1, len([c for c in chunks if c]))} "
          f"condition/controller pairs), {args.workers} workers", flush=True)
    # every finished job is saved at once; a restart skips the jobs already done
    cache = OUT / ".jobs"
    cache.mkdir(parents=True, exist_ok=True)

    # the saved jobs also depend on the task config, the disturbance file and the simulation code
    from sim.config import load_task
    from sim.disturbances import DISTURBANCE_YAML
    sim_src = "".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "sim").glob("*.py")))
    env_hash = hashlib.md5((json.dumps(load_task(), sort_keys=True, default=str)
                            + Path(DISTURBANCE_YAML).read_text(encoding="utf-8") + sim_src).encode()).hexdigest()

    def key(j):
        src = j["model"] or ""
        path = src.partition("@")[0]
        stamp = Path(path).stat().st_mtime if path and Path(path).exists() else 0
        # "v3": the key includes env_hash, so an edited config / disturbance file / sim code runs the jobs again
        return hashlib.md5(json.dumps(["v3", env_hash, j["name"], src, stamp, j["set"], j["profile"], j["seeds"],
                                       j["layouts"], j["scene"], j["estimator"]]).encode()).hexdigest()

    rows, todo = [], []
    for j in jobs:
        f = cache / f"{key(j)}.json"
        if f.exists() and not args.fresh:
            rows += json.loads(f.read_text())
        else:
            todo.append(j)
    print(f"{len(jobs) - len(todo)} jobs already done, {len(todo)} to run", flush=True)
    workers, done = args.workers, len(jobs) - len(todo)
    for attempt in range(6):
        if not todo:
            break
        ctx = mp.get_context("spawn")
        try:
            # one fresh process per job: memory cannot pile up from one layout to the next
            with ProcessPoolExecutor(workers, mp_context=ctx, max_tasks_per_child=1) as ex:
                futs = {ex.submit(run_group, j): j for j in todo}
                for fut in as_completed(futs):
                    sel = fut.result()
                    j = futs[fut]
                    (cache / f"{key(j)}.json").write_text(json.dumps(sel, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
                    rows += sel
                    todo.remove(j)
                    done += 1
                    if done % 10 == 0 or done == len(jobs):
                        print(f"  {done}/{len(jobs)} jobs done", flush=True)
        except BrokenProcessPool:
            workers = max(1, int(workers * 0.75))
            print(f"  a worker was killed (out of memory?); {len(todo)} jobs left, retrying with {workers} workers",
                  flush=True)
    if todo:
        raise SystemExit(f"{len(todo)} jobs could not be run; run the same command again to continue")
    base = [r for r in rows if r["controller"] == "classical"]
    for nm in ["baseline"] + names:
        sel = base + ([r for r in rows if r["model"] == nm] if nm != "baseline" else [])
        out = OUT / nm
        out.mkdir(parents=True, exist_ok=True)
        # keep earlier results of conditions this run did not evaluate (e.g. calm and disturbed in separate runs)
        done = {(r["profile"], r["set"]) for r in sel}
        if (out / "episodes.csv").exists():
            with open(out / "episodes.csv", encoding="utf-8") as f:
                sel = [r for r in csv.DictReader(f) if (r["profile"], r["set"]) not in done] + sel
        with open(out / "episodes.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in sel for k in r)), restval="")
            w.writeheader()
            w.writerows(sel)
    for nm in names:
        print(f"\n===== {nm}  ({OUT / nm / 'episodes.csv'})")
        compare([nm])


if __name__ == "__main__":
    main()
