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

"""Train the residual policy (TD3) on top of the baseline controller.

The last actor layer starts at zero, so at step 0 the policy adds nothing and the system is the baseline.
Every --val-every steps the policy is compared with the baseline on the validation layouts; the best
policy is kept as best.zip.

    python train.py --timesteps 100000 --envs 4 --profile nominal --out models/s1_a      stage A
    python train.py --resume models/s1_a/final.zip --timesteps 200000 --envs 4 --out models/s1
"""
import argparse
import csv
from pathlib import Path

import sim  # noqa: F401  sets one maths thread per process; must come before numpy
import numpy as np

from sim.config import ROOT, load_task


class ColoredNoise:
    """Temporally correlated exploration noise with power spectrum 1/f^beta (Eberhard et al., ICLR 2023,
    "Pink Noise Is All You Need"). beta = 0 is white noise, beta = 1 pink. One sequence per episode, unit variance
    per action dimension, scaled by sigma. White noise is averaged away by the offset filter; pink noise holds a
    correction for a while, so the critic sees what a sustained offset does."""
    def __init__(self, dim, sigma, beta=1.0, length=512, seed=0):
        self.dim, self.sigma, self.beta, self.length = dim, sigma, beta, length
        self.rng = np.random.default_rng(seed)
        self.reset()

    def _sequence(self):
        f = np.fft.rfftfreq(self.length)
        f[0] = f[1]                                     # lowest frequency: one cycle per sequence
        amp = f ** (-self.beta / 2.0)
        spec = amp * (self.rng.normal(size=(self.dim, f.size)) + 1j * self.rng.normal(size=(self.dim, f.size)))
        x = np.fft.irfft(spec, n=self.length, axis=-1)
        return (x - x.mean(axis=-1, keepdims=True)) / x.std(axis=-1, keepdims=True)

    def reset(self):
        self.seq, self.k = self._sequence(), 0

    def __call__(self):
        if self.k >= self.length:
            self.seq, self.k = self._sequence(), 0
        self.k += 1
        return (self.sigma * self.seq[:, self.k - 1]).astype(np.float32)


def asymmetric_policy(n_actor):
    """TD3 policy whose actor only sees the first n_actor observation entries (what the robot has); the critics see
    the whole observation, including the privileged ground truth appended by the env (Pinto et al., RSS 2018)."""
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
    from stable_baselines3.td3.policies import TD3Policy

    class ActorObs(BaseFeaturesExtractor):
        def __init__(self, observation_space, n=n_actor):
            super().__init__(observation_space, features_dim=n)
            self.n = n

        def forward(self, obs):
            return obs[:, :self.n]

    class AsymmetricTD3Policy(TD3Policy):
        def make_actor(self, features_extractor=None):
            return super().make_actor(ActorObs(self.observation_space))

    return AsymmetricTD3Policy


def phase_noise_factor(obs, scale):
    """Per-environment factor for the exploration noise from the phase one-hot at the start of the observation:
    scale = {"ALIGN": 0.25, ...}; phases not listed get 1. Small noise where the task is millimetre-precise lets the
    critic see that small corrections help (the full noise of ~3 mm swamps the 0.8 mm alignment tolerance)."""
    from sim.controller import PHASES
    obs = np.atleast_2d(np.asarray(obs, float))
    ph = np.argmax(obs[:, :len(PHASES)], axis=1)
    return np.array([float(scale.get(PHASES[i], 1.0)) for i in ph])


def ln_critic_policy(base=None):
    """TD3 policy whose critics have LayerNorm after every hidden layer (Linear -> LayerNorm -> ReLU), which keeps
    the value targets from drifting (Ball et al., ICML 2023; Nauman et al., 2024). The actor is unchanged."""
    import torch.nn as nn
    from stable_baselines3.td3.policies import TD3Policy

    class LNCriticTD3Policy(base or TD3Policy):
        def make_critic(self, features_extractor=None):
            critic = super().make_critic(features_extractor)
            for i, q in enumerate(list(critic.q_networks)):
                mods, layers = list(q), []
                for j, m in enumerate(mods):
                    layers.append(m)
                    if isinstance(m, nn.Linear) and j < len(mods) - 1:
                        layers.append(nn.LayerNorm(m.out_features))
                new = nn.Sequential(*layers)
                setattr(critic, f"qf{i}", new)
                critic.q_networks[i] = new
            return critic

    return LNCriticTD3Policy


def make_noise(n_envs, dim, sigma, beta, seed):
    # SB3 is imported here, not at the top, so validation workers (which import this file) do not load torch
    from stable_baselines3.common.noise import ActionNoise, NormalActionNoise, VectorizedActionNoise
    if beta <= 0:
        return VectorizedActionNoise(NormalActionNoise(np.zeros(dim), sigma * np.ones(dim)), n_envs)

    class Coloured(ColoredNoise, ActionNoise):
        pass

    vec = VectorizedActionNoise(Coloured(dim, sigma, beta), n_envs)
    vec.noises = [Coloured(dim, sigma, beta, seed=1000 * seed + i) for i in range(n_envs)]   # independent per env
    return vec


_VAL = {}


class NumpyActor:
    """An exported actor MLP (Linear-ReLU-...-Linear, then tanh for TD3 or clip for PPO) in numpy, so validation
    and evaluation workers do not load torch."""
    def __init__(self, path):
        w = np.load(path)
        self.layers, i = [], 0
        while f"w{i}" in w.files:
            self.layers.append((w[f"w{i}"], w[f"b{i}"]))
            i += 1
        self.out = str(w["out"]) if "out" in w.files else "tanh"

    def predict(self, obs, deterministic=True):
        h = np.asarray(obs, np.float32)
        n_in = self.layers[0][0].shape[1]
        if h.shape[-1] != n_in:
            from sim.env import PRIV_DIM
            if h.shape[-1] != n_in + PRIV_DIM:      # only the privileged critic part may be cut off
                raise ValueError(f"the actor expects {n_in} inputs but the observation has {h.shape[-1]}: "
                                 "wrong CABLE_TASK (config) for this model?")
            h = h[..., :n_in]
        for i, (W, b) in enumerate(self.layers):
            h = h @ W.T + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        if self.out == "tanh":
            return np.tanh(h), None
        return (np.clip(h, -1.0, 1.0) if self.out == "clip" else h), None


def export_actor(model, path):
    import torch
    lin = [m for m in model.actor.mu if isinstance(m, torch.nn.Linear)]
    np.savez(path, **{k: v for i, m in enumerate(lin) for k, v in
                      ((f"w{i}", m.weight.detach().cpu().numpy()), (f"b{i}", m.bias.detach().cpu().numpy()))})


def val_episode(job):
    """One validation episode (env and policy are cached between calls). Returns nan if the episode crashes."""
    policy_path, seed, kw = job[:3]
    dist = job[3] if len(job) > 3 else None          # "none" for the calm-water validation episodes
    try:
        from sim.episodes import make_env, run_episode
        key = repr(sorted(kw.items()))
        if _VAL.get("key") != key:
            _VAL["env"], _VAL["key"], _VAL["dist"] = make_env(**kw), key, None
        want = dist or kw.get("disturbances")
        if _VAL.get("dist", None) != want:
            if _VAL.get("dist", None) is not None or dist is not None:
                _VAL["env"].set_disturbances(want)
            _VAL["dist"] = want
        policy = None
        if policy_path == "linear":
            from evaluate import LinearCorrection      # the hand-written comparison, same seeds
            policy = LinearCorrection(1.0)
        elif policy_path:
            stamp = (policy_path, Path(policy_path).stat().st_mtime)
            if _VAL.get("stamp") != stamp:
                _VAL["policy"], _VAL["stamp"] = NumpyActor(policy_path), stamp
            policy = _VAL["policy"]
        info = run_episode(_VAL["env"], seed, policy)
        lat = info.get("insert_start_lateral")
        return float(info["success"]), (float("nan") if lat is None else 1000.0 * float(lat))
    except Exception as exc:                   # one broken episode must not stop the training
        print(f"  validation episode {seed} failed: {exc!r}", flush=True)
        _VAL.clear()
        return float("nan"), float("nan")


def env_fn(rank, args):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        from sim.episodes import make_env
        # the parallel envs share the layout pool between them (shard), see LayoutPoolEnv
        env = make_env(args.scene, None if args.scene else args.layouts, randomization=args.profile, residual=True,
                       estimator=args.estimator, disturbances=args.disturbances,
                       seed=args.seed + 1000 * rank + getattr(args, "seed_shift", 0),
                       shard=(rank, args.envs))
        return Monitor(env, info_keywords=("success", "failure_reason"))
    return _init


def main():
    task_cfg = load_task()
    rl = task_cfg.get("rl", {})
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timesteps", type=int, default=int(rl.get("total_timesteps", 300000)))
    ap.add_argument("--envs", type=int, default=1, help="parallel simulations")
    ap.add_argument("--profile", default="train", help="nominal | train | ood")
    ap.add_argument("--disturbances", default="all")
    ap.add_argument("--layouts", default="train", help="layout pool for training (none = reference scene)")
    ap.add_argument("--val-layouts", default="val")
    ap.add_argument("--val-disturbances", default=None,
                    help="disturbances of the validation episodes (default: those of --disturbances; for a "
                         "mix:..:<setA>|<setB> the last set, i.e. the target of a curriculum)")
    ap.add_argument("--scene", default=None, help="train on one scene instead of a layout pool")
    ap.add_argument("--estimator", default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "td3")
    ap.add_argument("--resume", type=Path, default=None, help="continue from a saved model (and its replay buffer)")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda:0 | cuda:1")
    ap.add_argument("--updates", type=int, default=None,
                    help="network updates per step of all envs (default: --envs, i.e. one update per sample)")
    ap.add_argument("--val-every", type=int, default=int(rl.get("val_every", 50000)))
    ap.add_argument("--val-episodes", type=int, default=int(rl.get("val_episodes", 24)))
    ap.add_argument("--val-seed", type=int, default=50000)
    ap.add_argument("--val-calm-episodes", type=int, default=0,
                    help="also validate this many calm-water episodes; best.zip then maximises success waves + calm")
    ap.add_argument("--val-workers", type=int, default=6, help="processes for the validation episodes")
    args = ap.parse_args()
    # the test layouts are never used for training or validation (no leak into training or model selection)
    if "test" in (str(args.layouts), str(args.val_layouts)):
        raise SystemExit("train.py: the 'test' layout pool is reserved for evaluate.py (no training or validation on it)")
    if args.layouts == "none":
        args.layouts = None
    if args.val_layouts == "none":
        args.val_layouts = None
    updates = args.updates or args.envs

    import torch
    from stable_baselines3 import TD3
    from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
    from stable_baselines3.common.noise import NormalActionNoise
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    from sim.episodes import make_env, run_episode
    from sim.layouts import pool
    from sim.scene import model_dir_for_scene

    sigma = float(rl.get("action_noise", 0.2))

    import torch.nn.functional as F
    from stable_baselines3.common.utils import polyak_update

    class ResidualTD3(TD3):
        """TD3 with three changes for a residual on top of a working controller:
        - warm-up with small Gaussian residuals around zero (not uniform random actions), so episodes still succeed
        - critic burn-in: until `actor_start` steps only the critics learn, the actor stays at zero. An untrained
          critic has random action gradients and would push the actor away from the baseline.
        - the actor loss is -Q / q_ref + reg * |a|^2 (the baseline, a = 0, is the prior): the residual only grows
          where the critic is consistently sure it helps, small random critic gradients are pulled back to zero."""
        actor_start, reg, q_ref, actor_lr = 0, 1.0, 10.0, 1e-4
        reg_final, reg_switch = 1.0, 10 ** 12          # pull towards zero: reg until reg_switch, then reg_final
        reg_table, max_grad_norm = None, 0.0           # optional: pull per phase (rl.actor_reg_phase), grad clipping

        def _noise(self, action_noise, n_envs):
            shape = (n_envs, *self.action_space.shape)
            eps = (np.asarray(action_noise(), float).reshape(shape) if action_noise is not None
                   else np.random.normal(0.0, sigma, size=shape))
            scale = getattr(self, "noise_phase_scale", None)
            if scale and self._last_obs is not None:      # less exploration noise in the precise phases
                eps = eps * phase_noise_factor(self._last_obs, scale)[:, None]
            return eps

        def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
            if self.num_timesteps < learning_starts:
                a = np.clip(self._noise(action_noise, n_envs), -1, 1)
                return a.astype(np.float32), a.astype(np.float32)
            if not getattr(self, "noise_phase_scale", None):
                return super()._sample_action(learning_starts, action_noise, n_envs)
            mu, _ = self.predict(self._last_obs, deterministic=True)       # TD3: the deterministic actor
            a = np.clip(self.policy.scale_action(mu) + self._noise(action_noise, n_envs), -1, 1).astype(np.float32)
            return self.policy.unscale_action(a), a

        def train(self, gradient_steps, batch_size=100):
            self.policy.set_training_mode(True)
            self._update_learning_rate([self.critic.optimizer])
            for g in self.actor.optimizer.param_groups:
                g["lr"] = self.actor_lr
            actor_on = self.num_timesteps >= self.actor_start
            a_losses, c_losses, a_size = [], [], []
            for _ in range(gradient_steps):
                self._n_updates += 1
                d = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
                disc = getattr(d, "discounts", None)
                disc = self.gamma if disc is None else disc
                with torch.no_grad():
                    noise = (torch.randn_like(d.actions) * self.target_policy_noise).clamp(-self.target_noise_clip,
                                                                                            self.target_noise_clip)
                    a2 = (self.actor_target(d.next_observations) + noise).clamp(-1, 1)
                    q2 = torch.min(torch.cat(self.critic_target(d.next_observations, a2), dim=1), dim=1, keepdim=True)[0]
                    y = d.rewards + (1 - d.dones) * disc * q2
                c_loss = sum(F.mse_loss(q, y) for q in self.critic(d.observations, d.actions))
                self.critic.optimizer.zero_grad()
                c_loss.backward()
                if self.max_grad_norm:
                    torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic.optimizer.step()
                c_losses.append(c_loss.item())
                if self._n_updates % self.policy_delay == 0:
                    if actor_on:
                        pi = self.actor(d.observations)
                        q = self.critic.q1_forward(d.observations, pi)
                        if self.reg_table is not None:        # pull towards zero per phase (weak where mm matter)
                            from sim.controller import PHASES
                            ph = d.observations[:, :len(PHASES)].argmax(dim=1)
                            reg = self.reg_table.to(pi.device)[ph]
                            a_loss = -q.mean() / self.q_ref + (reg * (pi ** 2).sum(dim=1)).mean()
                        else:
                            reg = self.reg_final if self.num_timesteps >= self.reg_switch else self.reg
                            a_loss = -q.mean() / self.q_ref + reg * (pi ** 2).sum(dim=1).mean()
                        self.actor.optimizer.zero_grad()
                        a_loss.backward()
                        if self.max_grad_norm:
                            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                        self.actor.optimizer.step()
                        a_losses.append(a_loss.item())
                        a_size.append(pi.abs().mean().item())
                        polyak_update(self.actor.parameters(), self.actor_target.parameters(), self.tau)
                    polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
            self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
            self.logger.record("train/critic_loss", np.mean(c_losses))
            if a_losses:
                self.logger.record("train/actor_loss", np.mean(a_losses))
                self.logger.record("train/residual_size", np.mean(a_size))
            self.last_stats = (np.mean(c_losses), np.mean(a_size) if a_size else 0.0, actor_on)

    def configure(model):
        model.noise_phase_scale = dict(rl.get("noise_phase_scale") or {})
        if model.noise_phase_scale:
            print(f"exploration noise per phase: x{model.noise_phase_scale} (other phases x1)", flush=True)
        model.actor_start = int(rl.get("learning_starts", 5000)) + int(rl.get("critic_burn_in", 20000))
        model.reg = float(rl.get("actor_reg", 1.0))
        model.reg_final = float(rl.get("actor_reg_final", model.reg))
        model.reg_switch = int(rl.get("actor_reg_switch", 10 ** 12))
        model.q_ref = float(rl.get("actor_q_ref", 10.0))
        rp = rl.get("actor_reg_phase")
        if rp:
            from sim.controller import PHASES
            other = float(rp.get("other", model.reg))
            model.reg_table = torch.tensor([float(rp.get(ph, other)) for ph in PHASES], dtype=torch.float32)
            print(f"pull towards zero per phase: {dict(rp)} (replaces actor_reg / actor_reg_final)", flush=True)
        model.max_grad_norm = float(rl.get("max_grad_norm", 0.0) or 0.0)
        if model.max_grad_norm:
            print(f"gradient clipping at norm {model.max_grad_norm:g}", flush=True)
        model.actor_lr = float(rl.get("actor_learning_rate", 1e-4))
        model.learning_rate = float(rl.get("learning_rate", 3e-4))     # critics; also applied to a resumed model
        model._setup_lr_schedule()
        print(f"learning rates: critic {model.learning_rate:g}, actor {model.actor_lr:g}", flush=True)
        model.target_policy_noise = float(rl.get("target_noise", 0.1))
        model.target_noise_clip = float(rl.get("target_noise_clip", 0.3))
        model.gradient_steps = updates
        model.action_noise = make_noise(model.n_envs, model.action_space.shape[0], sigma,
                                        float(rl.get("noise_color", 0.0)), args.seed)

    class Curriculum(BaseCallback):
        """rl.curriculum: [{at: 1000000, profiles: [nominal, train, train_wide]}, ...]: from step `at` on, the
        training episodes draw their profile from `profiles` (validation keeps --profile), and / or their
        disturbances from `disturbances: "mix:<p_calm>:<p_partial>:<setA>|<setB>"` (validation keeps its own)."""
        def __init__(self):
            super().__init__()
            self.stages = sorted(rl.get("curriculum") or [], key=lambda st: int(st["at"]))
            self.done = 0

        def _on_step(self):
            while self.done < len(self.stages) and self.num_timesteps >= int(self.stages[self.done]["at"]):
                st = self.stages[self.done]
                if st.get("profiles"):
                    prof = list(st["profiles"])
                    self.training_env.env_method("set_profile_choices", prof)
                    print(f"[{self.num_timesteps:>8d}] curriculum: training episodes now draw from {prof}", flush=True)
                if st.get("disturbances"):
                    self.training_env.env_method("set_dist_mix", str(st["disturbances"]))
                    print(f"[{self.num_timesteps:>8d}] curriculum: training disturbances now {st['disturbances']}",
                          flush=True)
                self.done += 1
            return True

    class Progress(BaseCallback):
        def __init__(self):
            super().__init__()
            self.results, self.sizes, self.lens, self.reasons, self.envs = [], [], [], [], []

        def _on_step(self):
            # exploration noise: sigma from action_noise down to action_noise_final once the actor learns
            s1 = float(rl.get("action_noise_final", sigma))
            end = int(getattr(self.model, "_total_timesteps", 0) or args.timesteps)   # the step this run ends at
            frac = np.clip((self.num_timesteps - self.model.actor_start) /
                           max(1, end - self.model.actor_start), 0.0, 1.0)
            for nz in getattr(self.model.action_noise, "noises", []):
                if hasattr(nz, "seq"):
                    nz.sigma = sigma + (s1 - sigma) * frac
            for env_i, info in enumerate(self.locals.get("infos", [])):
                if "episode" in info:
                    self.results.append(float(info.get("success", 0.0)))
                    self.lens.append(float(info["episode"].get("l", 0)))
                    self.reasons.append(str(info.get("failure_reason") or "-").split(":")[-1])
                    self.envs.append(env_i)
                    self.sizes.append(np.sqrt(info.get("residual_effort", 0.0) / max(info.get("t", 1.0), 1e-3) / n))
                    if len(self.results) % 10 == 0:
                        rate = np.mean(self.results[-50:])
                        self.logger.record("rollout/success_last50", rate)
                        stats = getattr(self.model, "last_stats", None)
                        if stats is None:
                            state = "warm-up, no network updates yet"
                        else:
                            c_loss, a_size, on = stats
                            state = (f"actor |a| {a_size:.3f} ({'learning' if on else 'frozen, critic burn-in'}), "
                                     f"critic loss {c_loss:.3f}")
                        nz = getattr(self.model.action_noise, "noises", [None])[0]
                        from collections import Counter
                        fails = Counter(r for r, s in zip(self.reasons[-50:], self.results[-50:]) if s < 0.5)
                        busiest = max(Counter(self.envs[-50:]).values())
                        print(f"[{self.num_timesteps:>8d}] {len(self.results)} episodes, success (last 50) {100*rate:.0f} %, "
                              f"rms action {np.mean(self.sizes[-50:]):.2f}, noise {getattr(nz, 'sigma', sigma):.3f}, {state}"
                              f" | {np.mean(self.lens[-50:]):.0f} decisions/episode, one simulation gave {busiest}/50"
                              + (", failures: " + ", ".join(f"{k} {v}" for k, v in fails.most_common(3)) if fails else ""),
                              flush=True)
            return True

    class Validation(BaseCallback):
        def __init__(self):
            super().__init__()
            self.base, self.pool, self.next, self.best = None, None, args.val_every, -1.0
            self.log = args.out / "validation.csv"
            if self.log.exists():       # resumed into the same folder: keep the earlier best (as ppo.py)
                with open(self.log, encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                for r in rows:
                    sc = float(r["policy_success"]) + (float(r["policy_calm"]) if r.get("policy_calm") else 0.0)
                    self.best = max(self.best, sc)
                if rows:
                    print(f"validation.csv found: best score so far {self.best:.3f} is kept", flush=True)

        def _on_training_start(self):
            # after --resume the step counter continues: next validation at the next multiple of val_every
            if args.val_every > 0:
                self.next = (self.num_timesteps // args.val_every + 1) * args.val_every
            # the untrained start (zero residual: exactly the baseline) is best.zip until a validated policy beats
            # the baseline (it was the best validated checkpoint even when that one was worse than the baseline)
            if self.num_timesteps == 0 and not args.resume:
                self.model.save(str(args.out / "best"))
                self.start_is_best = True

        def _rate(self, policy_path, calm=False):
            # same seeds every time (paired with the baseline); jobs grouped by layout so a worker keeps one loaded
            vd = args.val_disturbances or args.disturbances
            if str(vd).startswith("mix"):          # mix:<p_calm>:<p_partial>[:<set>] -> the set at full strength
                vd = ((str(vd).split(":", 3) + ["", "", ""])[3] or "all").split("|")[-1]
            kw = dict(scene=args.scene, layouts=None if args.scene else args.val_layouts, randomization=args.profile,
                      residual=True, estimator=args.estimator, disturbances=vd, max_loaded=2)
            n_ep = args.val_calm_episodes if calm else args.val_episodes
            seeds = sorted((args.val_seed + k for k in range(n_ep)), key=lambda s: (s % 8, s))
            jobs = [(policy_path, s, kw, "none" if calm else vd) for s in seeds]
            res = None
            for attempt in range(2):
                if args.val_workers <= 1:
                    break
                try:
                    if self.pool is None:
                        import multiprocessing as mp
                        from concurrent.futures import ProcessPoolExecutor
                        self.pool = ProcessPoolExecutor(args.val_workers, mp_context=mp.get_context("spawn"))
                    chunk = max(1, len(jobs) // args.val_workers)
                    res = list(self.pool.map(val_episode, jobs, chunksize=chunk))
                    break
                except Exception as exc:       # a worker died (e.g. out of memory): new pool, then in-process
                    print(f"  validation workers failed ({exc!r}), retrying", flush=True)
                    self.pool.shutdown(wait=False, cancel_futures=True)
                    self.pool = None
            if res is None:
                res = [val_episode(j) for j in jobs]
            succ = [r[0] for r in res if r[0] == r[0]]
            lat = [r[1] for r in res if r[1] == r[1]]
            return (float(np.mean(succ)) if succ else float("nan")), (float(np.mean(lat)) if lat else float("nan"))

        def _on_step(self):
            if args.val_every <= 0 or self.num_timesteps < self.next:
                return True
            self.next += args.val_every
            calm = args.val_calm_episodes > 0
            if self.base is None:
                self.base, self.base_lat = self._rate(None)
                self.lin, self.lin_lat = self._rate("linear")
                self.base_c = self._rate(None, True)[0] if calm else float("nan")
                self.lin_c = self._rate("linear", True)[0] if calm else float("nan")
                if getattr(self, "start_is_best", False):     # best.zip = the start: its score is the baseline's
                    self.best = max(self.best, self.base + (self.base_c if calm else 0.0))
                if not self.log.exists():
                    self.log.write_text("steps,policy_success,baseline_success,linear_success"
                                        + (",policy_calm,baseline_calm,linear_calm" if calm else "")
                                        + ",policy_lat_mm,baseline_lat_mm,linear_lat_mm\n", encoding="utf-8")
            export_actor(self.model, str(args.out / "current_actor.npz"))
            rate, lat = self._rate(str(args.out / "current_actor.npz"))
            rate_c = self._rate(str(args.out / "current_actor.npz"), True)[0] if calm else float("nan")
            with open(self.log, encoding="utf-8") as f:
                has_lat = "policy_lat_mm" in f.readline()     # (a validation.csv of an older run has no such columns)
            with open(self.log, "a", encoding="utf-8") as f:
                f.write(f"{self.num_timesteps},{rate:.4f},{self.base:.4f},{self.lin:.4f}"
                        + (f",{rate_c:.4f},{self.base_c:.4f},{self.lin_c:.4f}" if calm else "")
                        + (f",{lat:.3f},{self.base_lat:.3f},{self.lin_lat:.3f}" if has_lat else "") + "\n")
            self.logger.record("val/success", rate)
            self.logger.record("val/insert_lateral_mm", lat)
            print(f"[{self.num_timesteps:>8d}] validation: policy {100*rate:.0f} %, baseline {100*self.base:.0f} %, "
                  f"linear {100*self.lin:.0f} %"
                  + (f" | calm: policy {100*rate_c:.0f} %, baseline {100*self.base_c:.0f} %, "
                     f"linear {100*self.lin_c:.0f} %" if calm else "")
                  + f" | sideways at insert: policy {lat:.2f} mm, baseline {self.base_lat:.2f} mm, "
                    f"linear {self.lin_lat:.2f} mm", flush=True)
            score = rate + (rate_c if calm else 0.0)      # disturbed and calm water count equally
            if score > self.best:
                self.best = score
                self.model.save(str(args.out / "best"))
                print(f"           new best.zip (score {score:.3f})", flush=True)
            return True

        def _on_training_end(self):
            if self.pool is not None:
                self.pool.shutdown()

    args.out.mkdir(parents=True, exist_ok=True)
    for split in {args.layouts, args.val_layouts} - {None}:     # build the layout models before the workers start
        for p in pool(split):
            model_dir_for_scene(p)
    args.seed_shift = 0
    if args.resume:        # new training scenarios after a resume (as ppo.py): the same --seed would replay the old ones
        import json, zipfile
        with zipfile.ZipFile(str(args.resume)) as z:
            steps0 = int(json.loads(z.read("data")).get("num_timesteps", 0))
        args.seed_shift = 7919 * (steps0 // 1000)
        print(f"resumed at step {steps0}: training scenarios seeded with shift {args.seed_shift}", flush=True)
    venv = (SubprocVecEnv if args.envs > 1 else DummyVecEnv)([env_fn(i, args) for i in range(args.envs)])
    n = venv.action_space.shape[0]
    try:
        import tensorboard  # noqa: F401
        tb = str(args.out / "tb")
    except ImportError:
        tb = None

    from sim.env import PRIV_DIM
    n_priv = PRIV_DIM if task_cfg["residual"].get("privileged_critic", False) else 0
    n_actor = venv.observation_space.shape[0] - n_priv
    policy = asymmetric_policy(n_actor) if n_priv else "MlpPolicy"
    if rl.get("critic_layer_norm", False):
        policy = ln_critic_policy(policy if n_priv else None)
        print("critics: LayerNorm after every hidden layer", flush=True)
    if args.resume:
        model = ResidualTD3.load(str(args.resume), env=venv, device=args.device)
        rb = args.resume.parent / "replay_buffer.pkl"
        if rb.exists():
            model.load_replay_buffer(str(rb))
    else:
        model = ResidualTD3(
            policy, venv, learning_rate=float(rl.get("learning_rate", 3e-4)),
            buffer_size=int(rl.get("buffer_size", 300000)), learning_starts=int(rl.get("learning_starts", 5000)),
            batch_size=int(rl.get("batch_size", 256)), gamma=float(rl.get("gamma", 0.99)), tau=float(rl.get("tau", 0.005)),
            train_freq=(1, "step"), gradient_steps=updates, action_noise=NormalActionNoise(np.zeros(n), sigma * np.ones(n)),
            policy_kwargs={"net_arch": list(rl.get("net_arch", [256, 256]))},
            n_steps=int(rl.get("n_steps", 1)),
            seed=args.seed, device=args.device, verbose=0, tensorboard_log=tb)
        if int(rl.get("n_steps", 1)) > 1:
            print(f"{int(rl['n_steps'])}-step returns", flush=True)
        with torch.no_grad():      # zero-initialised residual
            for actor in (model.actor, model.actor_target):
                last = [m for m in actor.mu if isinstance(m, torch.nn.Linear)][-1]
                last.weight.zero_()
                last.bias.zero_()
    configure(model)

    task = load_task()
    res, rw = task["residual"], task["reward"]
    from sim.config import TASK_YAML
    print(f"train.py version 6 (TD3 residual), config {TASK_YAML.name}")
    print(f"actor sees {n_actor} inputs, critic sees {n_actor + n_priv} "
          f"({'privileged ground truth for the critic' if n_priv else 'symmetric'})")
    print(f"residual: phases {res.get('active_phases')}, frame {res.get('frame', 'base')}, "
          f"decimation {res.get('decimation', 1)} | reward: align {rw.get('align', 0)}, action {rw['action']} | "
          + ("pull towards zero per phase (see above)" if model.reg_table is not None else
             f"actor_reg {model.reg}" + (f" -> {model.reg_final} from step {model.reg_switch}"
                                         if model.reg_switch < 10 ** 12 else "")))
    print(f"actor frozen until step {model.actor_start} (critic burn-in), exploration noise {sigma} -> "
          f"{float(rl.get('action_noise_final', sigma))}, "
          f"colour {float(rl.get('noise_color', 0.0))} ({'white' if float(rl.get('noise_color', 0.0)) <= 0 else 'pink'})")
    print(f"TD3: {args.timesteps} steps, {args.envs} envs, {updates} updates per step, profile {args.profile}, disturbances {args.disturbances}, "
          f"layouts {args.scene or args.layouts or 'reference'}, device {model.device}")
    ckpt = CheckpointCallback(save_freq=max(1, 25000 // args.envs), save_path=str(args.out / "checkpoints"),
                              name_prefix="td3")
    try:
        model.learn(total_timesteps=args.timesteps, callback=[ckpt, Progress(), Validation(), Curriculum()],
                    reset_num_timesteps=args.resume is None)
    finally:                                   # also after a crash or Ctrl+C, so --resume can continue
        model.save(str(args.out / "final"))
        model.save_replay_buffer(str(args.out / "replay_buffer.pkl"))
    print(f"saved {args.out / 'final.zip'}")
    venv.close()


if __name__ == "__main__":
    main()
