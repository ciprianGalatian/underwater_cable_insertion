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

"""Residual policy trained with Augmented Random Search (Mania, Guy & Recht, NeurIPS 2018, ARS V2-t).

    python ars.py --seed 1 --out models/ars1                  train (all cores by default)
    python ars.py --seed 1 --out models/ars1 --resume         continue a stopped run

The residual is a linear map from the actor observation (the same 72 inputs the TD3 actor and the linear
correction get, never the privileged part) to the 4 residual actions:  a = clip(M (s - mu) / sd, -1, 1).
M starts at zero, so the residual starts as the baseline. Each iteration perturbs M in random directions,
runs every direction + and - on the same seeds (same layout, same disturbances), and moves M towards the
directions with the higher episode return. No critic: the effect of a correction is measured on whole
episodes, which is what TD3's critic could not resolve. The observation mean / std are running statistics
of all states seen (ARS V2).

Writes to --out: progress.csv, validation.csv, current.npz, best.npz (best validation), state.npz (resume).
"""
import argparse
import csv
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

import sim  # noqa: F401  (environment variables for MuJoCo)
from sim.config import load_task


class ArsPolicy:
    """a = clip(M (s - mu) / sd, -1, 1) on the first n observation entries (normalised inputs clipped to +-5)."""
    def __init__(self, M, mu, sd):
        self.M, self.mu, self.sd = np.asarray(M, float), np.asarray(mu, float), np.asarray(sd, float)

    def predict(self, obs, deterministic=True):
        s = np.asarray(obs, float)
        if s.shape[-1] != self.M.shape[1]:
            from sim.env import PRIV_DIM
            if s.shape[-1] != self.M.shape[1] + PRIV_DIM:
                raise ValueError(f"the policy expects {self.M.shape[1]} inputs but the observation has "
                                 f"{s.shape[-1]}: wrong CABLE_TASK (config) for this model?")
            s = s[..., :self.M.shape[1]]
        z = np.clip((s - self.mu) / self.sd, -5.0, 5.0)
        return np.clip(z @ self.M.T, -1.0, 1.0).astype(np.float32), None


def load_policy(path):
    """An exported policy: ARS (M, mu, sd) or a TD3 actor exported by train.py."""
    w = np.load(path)
    if "M" in w.files:
        return ArsPolicy(w["M"], w["mu"], w["sd"])
    from train import NumpyActor
    return NumpyActor(path)


_W = {}


def rollout(job):
    """One episode in a worker (env cached). Returns return, success and the observation statistics."""
    kind, M, mu, sd, seed, kw = job
    from sim.episodes import make_env
    key = repr(sorted(kw.items()))
    if _W.get("key") != key:
        _W["env"], _W["key"] = make_env(**kw), key
    env = _W["env"]
    n = len(mu)
    if kind == "ars":
        pol = ArsPolicy(M, mu, sd)
    elif kind == "linear":
        from evaluate import LinearCorrection
        pol = LinearCorrection(1.0)
    else:
        pol = None
    try:
        obs, _ = env.reset(seed=seed)
        ret, s1, s2, cnt = 0.0, np.zeros(n), np.zeros(n), 0
        while True:
            x = np.asarray(obs, float)[:n]
            s1 += x
            s2 += x * x
            cnt += 1
            a = pol.predict(obs)[0] if pol is not None else np.zeros(env.action_space.shape, np.float32)
            obs, r, term, trunc, info = env.step(a)
            ret += float(r)
            if term or trunc:
                break
        return ret, float(info.get("success", 0.0)), s1, s2, cnt
    except Exception as exc:                 # a broken episode counts as missing, not as a crash of the run
        print(f"  episode {seed} failed: {exc!r}", flush=True)
        _W.clear()
        return float("nan"), float("nan"), np.zeros(n), np.zeros(n), 0


def rollout_many(jobs):
    """Several episodes of the same layout in one worker (one layout load)."""
    return [rollout(j) for j in jobs]


def main():
    task = load_task()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iterations", type=int, default=150)
    ap.add_argument("--directions", type=int, default=24, help="random directions per iteration")
    ap.add_argument("--top", type=int, default=12, help="best directions used for the update")
    ap.add_argument("--seeds-per-direction", type=int, default=2, help="episodes per direction and sign")
    ap.add_argument("--nu", type=float, default=0.025, help="perturbation size (0.025 -> about 3 mm)")
    ap.add_argument("--alpha", type=float, default=0.02, help="step size")
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--profile", default="train")
    ap.add_argument("--disturbances", default="all")
    ap.add_argument("--layouts", default="train")
    ap.add_argument("--val-layouts", default="val")
    ap.add_argument("--val-every", type=int, default=10, help="iterations between validations")
    ap.add_argument("--val-episodes", type=int, default=64)
    ap.add_argument("--val-seed", type=int, default=50000)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from sim.env import PRIV_DIM
    from sim.episodes import make_env
    from sim.layouts import pool
    probe = make_env(None, args.layouts, randomization=args.profile, residual=True,
                     disturbances=args.disturbances, max_loaded=1)
    n_obs = probe.observation_space.shape[0] - (PRIV_DIM if task["residual"].get("privileged_critic") else 0)
    n_act = probe.action_space.shape[0]
    probe.close()
    n_train = len(pool(args.layouts))
    n_val = len(pool(args.val_layouts))
    kw_train = dict(scene=None, layouts=args.layouts, randomization=args.profile, residual=True,
                    disturbances=args.disturbances, max_loaded=1)
    kw_val = dict(kw_train, layouts=args.val_layouts)

    rng = np.random.default_rng(args.seed)
    M = np.zeros((n_act, n_obs))
    s1, s2, cnt, it0, best = np.zeros(n_obs), np.zeros(n_obs), 0, 0, -1.0
    base = lin = None
    st = args.out / "state.npz"
    if args.resume and st.exists():
        z = np.load(st, allow_pickle=True)
        M, s1, s2, cnt, it0, best = z["M"], z["s1"], z["s2"], int(z["cnt"]), int(z["it"]), float(z["best"])
        base, lin = float(z["base"]), float(z["lin"])
        rng = np.random.default_rng([args.seed, it0])
        print(f"resumed at iteration {it0}", flush=True)

    def stats():
        if cnt < 2:
            return np.zeros(n_obs), np.ones(n_obs)
        mu = s1 / cnt
        return mu, np.sqrt(np.maximum(s2 / cnt - mu * mu, 0.0)) + 1e-2

    print(f"ARS V2-t: linear residual {n_act}x{n_obs} from zero, {args.directions} directions x 2 signs x "
          f"{args.seeds_per_direction} seeds = {2 * args.directions * args.seeds_per_direction} episodes per iteration, "
          f"top {args.top}, nu {args.nu}, alpha {args.alpha}, {args.workers} workers, profile {args.profile}, "
          f"disturbances {args.disturbances}, layouts {args.layouts}", flush=True)

    ctx = mp.get_context("spawn")

    def pool(workers):
        # a worker is replaced after 4 groups: memory is not fully returned after a layout is unloaded,
        # so a long-lived worker that keeps switching layouts grows until the machine runs out of memory
        return ProcessPoolExecutor(workers, mp_context=ctx, max_tasks_per_child=4)

    ex = [pool(args.workers)]

    def run(jobs, n_layouts):
        # one group = episodes of one layout (at most ~len/workers of them), so a worker loads one layout per group
        per = max(1, -(-len(jobs) // args.workers))
        groups, by_layout = [], {}
        for i, j in enumerate(jobs):
            by_layout.setdefault(j[4] % n_layouts, []).append(i)
        for idx in by_layout.values():
            groups += [idx[k:k + per] for k in range(0, len(idx), per)]
        for attempt in range(3):
            try:
                out = [None] * len(jobs)
                for g, res in zip(groups, ex[0].map(rollout_many, [[jobs[i] for i in g] for g in groups])):
                    for i, r in zip(g, res):
                        out[i] = r
                return out
            except BrokenProcessPool:
                args.workers = max(1, int(args.workers * 0.75))
                print(f"  a worker was killed (out of memory?), restarting with {args.workers} workers", flush=True)
                ex[0] = pool(args.workers)
        raise SystemExit("workers keep dying; run again with --resume and fewer --workers")

    def validate(kind, M_=None):
        mu, sd = stats()
        seeds = [args.val_seed + k for k in range(args.val_episodes)]
        res = run([(kind, M_, mu, sd, s, kw_val) for s in seeds], n_val)
        ok = [r[1] for r in res if r[1] == r[1]]
        return float(np.mean(ok)) if ok else float("nan")

    if base is None:
        base, lin = validate("zero"), validate("linear")
    vlog, plog = args.out / "validation.csv", args.out / "progress.csv"
    if not vlog.exists():
        vlog.write_text("iteration,episodes,policy_success,baseline_success,linear_success\n")
    if not plog.exists():
        plog.write_text("iteration,episodes,mean_return,success,top_return,update_norm,M_norm,seconds\n")
    print(f"validation ({args.val_episodes} episodes): baseline {100 * base:.0f} %, linear {100 * lin:.0f} %", flush=True)

    m = args.seeds_per_direction
    for it in range(it0, args.iterations):
        t0 = time.time()
        mu, sd = stats()
        d = rng.normal(size=(args.directions, n_act, n_obs))
        seeds = (np.int64(args.seed) * 10_000_000 + it * 1000 + np.arange(args.directions * m)).reshape(args.directions, m)
        jobs = [("ars", M + sign * args.nu * d[k], mu, sd, int(seeds[k, j]), kw_train)
                for k in range(args.directions) for sign in (1, -1) for j in range(m)]
        res = run(jobs, n_train)
        R = np.array([r[0] for r in res]).reshape(args.directions, 2, m)
        S = np.array([r[1] for r in res])
        for r in res:
            s1 += r[2]
            s2 += r[3]
            cnt += r[4]
        R = np.nanmean(R, axis=2)                       # mean over seeds -> (directions, 2)
        keep = np.isfinite(R).all(axis=1)
        R, dk = R[keep], d[keep]
        top = np.argsort(-np.max(R, axis=1))[:min(args.top, len(R))]
        sigma_r = np.std(R[top]) + 1e-6
        step = args.alpha / (len(top) * sigma_r) * np.einsum("k,kij->ij", R[top, 0] - R[top, 1], dk[top])
        M = M + step
        n_ep = (it + 1) * len(jobs)
        row = [it + 1, n_ep, np.nanmean(R), np.nanmean(S), np.max(R), np.linalg.norm(step), np.linalg.norm(M),
               time.time() - t0]
        with open(plog, "a") as f:
            f.write(",".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in row) + "\n")
        print(f"[it {it + 1:>3d} | {n_ep:>6d} episodes] return {np.nanmean(R):7.2f}, success {100 * np.nanmean(S):3.0f} %, "
              f"|M| {np.linalg.norm(M):.3f}, {time.time() - t0:.0f} s", flush=True)
        mu, sd = stats()
        np.savez(args.out / "current.npz", M=M, mu=mu, sd=sd)
        if (it + 1) % args.val_every == 0 or it + 1 == args.iterations:
            rate = validate("ars", M)
            with open(vlog, "a") as f:
                f.write(f"{it + 1},{n_ep},{rate:.4f},{base:.4f},{lin:.4f}\n")
            print(f"[it {it + 1:>3d}] validation: policy {100 * rate:.0f} %, baseline {100 * base:.0f} %, "
                  f"linear {100 * lin:.0f} %", flush=True)
            if rate > best:
                best = rate
                np.savez(args.out / "best.npz", M=M, mu=mu, sd=sd)
        np.savez(st, M=M, s1=s1, s2=s2, cnt=cnt, it=it + 1, best=best, base=base, lin=lin)
    ex[0].shutdown()
    print(f"done, best validation {100 * best:.0f} %, saved {args.out / 'best.npz'}", flush=True)


if __name__ == "__main__":
    main()
