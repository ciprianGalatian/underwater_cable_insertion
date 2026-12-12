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

"""Randomised scene layouts: train, validation and test pools."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import gymnasium as gym
import numpy as np

from .config import ROOT, load_scene, load_task

LAYOUT_DIR = ROOT / "config" / "layouts"
SPLITS = ("train", "val", "test")
SEED_BLOCK = {"train": 100000, "val": 200000, "test": 300000}

# Cable routing templates for the target cable (anchor + path), as in the standard scenes s01/s05/s06.
PATHS = {   # all from the seabed termination in front of the vehicle (anchor in config/scene.yaml)
    "reference": {"anchor": [0.345, 0.0, 0.03], "path": [[0.44, 0.0, 0.012], [0.52, 0.06, 0.012], [0.48, 0.15, 0.012],
                                                         [0.40, 0.10, 0.03], [0.40, -0.04, 0.10], [0.41, -0.13, 0.22],
                                                         [0.40, -0.13, 0.36]]},
    "long_slack": {"anchor": [0.345, 0.0, 0.03], "path": [[0.44, 0.0, 0.012], [0.56, 0.08, 0.012], [0.52, 0.22, 0.012],
                                                          [0.38, 0.24, 0.012], [0.34, 0.10, 0.03], [0.40, -0.04, 0.10],
                                                          [0.41, -0.13, 0.22], [0.40, -0.13, 0.36]]},
    "short": {"anchor": [0.345, 0.0, 0.03], "path": [[0.42, -0.03, 0.06], [0.41, -0.10, 0.20], [0.40, -0.13, 0.34]]},
}

DEFAULT_RANGES = {
    "train": {
        "tray_dx": [-0.03, 0.03], "tray_dy": [-0.03, 0.03], "tray_dz": [-0.01, 0.01], "tray_dyaw_deg": [-15, 15],
        "rec_dx": [-0.02, 0.04], "rec_dy": [-0.02, 0.03], "rec_dz": [-0.05, 0.06], "rec_dyaw_deg": [-15, 15],
        "mirror_prob": 0.3,
        "cable_E": [3.0e6, 7.0e7], "cable_density": [1300, 1900],
        "cable_paths": ["reference", "long_slack"],
        "rec_clearance": [0.0008, 0.0012], "connector_mass": [0.25, 0.45],
        "rocks": [0, 2],
    },
    "test": {
        "tray_dx": [-0.04, 0.05], "tray_dy": [-0.05, 0.05], "tray_dz": [-0.02, 0.02], "tray_dyaw_deg": [-30, 30],
        "rec_dx": [-0.03, 0.05], "rec_dy": [-0.03, 0.04], "rec_dz": [-0.07, 0.08], "rec_dyaw_deg": [-25, 25],
        "mirror_prob": 0.5,
        "cable_E": [2.0e6, 1.0e8], "cable_density": [1200, 2200],
        "cable_paths": ["reference", "long_slack", "short"],
        "rec_clearance": [0.0005, 0.0012], "connector_mass": [0.20, 0.60],
        "rocks": [0, 3],
    },
}


def layout_config() -> dict:
    """task.yaml layouts: section merged over the defaults."""
    cfg = (load_task().get("layouts") or {})
    ranges = {k: {**DEFAULT_RANGES[k], **((cfg.get("ranges") or {}).get(k) or {})} for k in DEFAULT_RANGES}
    return {"count": {**{"train": 24, "val": 8, "test": 12}, **(cfg.get("count") or {})},
            "ranges": ranges}


def _u(rng, lo_hi):
    lo, hi = lo_hi
    return float(rng.uniform(lo, hi))


def _mirror(cfg: dict) -> None:
    """Mirror the work site about the vehicle's x-z plane (the vehicle and its camera stay as they are)."""
    for key in ("tray", "receptacle", "junction_box"):
        cfg[key]["pos"][1] = -cfg[key]["pos"][1]
    for key in ("tray", "receptacle"):
        r = cfg[key].get("rpy", [0, 0, 0])
        cfg[key]["rpy"] = [-r[0], r[1], -r[2]]
    for c in cfg["cables"]:
        c["anchor"]["pos"][1] = -c["anchor"]["pos"][1]
        d = c["anchor"].get("direction")
        if d:
            c["anchor"]["direction"] = [d[0], -d[1], d[2]]
        c["path"] = [[p[0], -p[1], p[2]] for p in c.get("path") or []]
        if isinstance(c.get("end"), list):
            c["end"] = [c["end"][0], -c["end"][1], c["end"][2]]
    for pr in cfg["props"]:
        pr["pos"][1] = -pr["pos"][1]
        r = pr.get("rpy", [0, 0, 0])
        pr["rpy"] = [-r[0], r[1], -r[2]]


def sample_layout(base: dict, ranges: dict, rng: np.random.Generator) -> tuple[dict, dict]:
    """One random layout from the reference scene. Returns (scene cfg, sampled factors)."""
    cfg = copy.deepcopy(base)
    f = {}
    tgt = next(c for c in cfg["cables"] if c["name"] == cfg["task"]["target_cable"])
    # cable routing first (in the reference frame), the tray offset is then applied to the path's end
    f["cable_path"] = str(rng.choice(ranges["cable_paths"]))
    tpl = PATHS[f["cable_path"]]
    tgt["anchor"]["pos"] = list(tpl["anchor"])
    tgt["path"] = [list(p) for p in tpl["path"]]
    for k in ("tray_dx", "tray_dy", "tray_dz", "tray_dyaw_deg", "rec_dx", "rec_dy", "rec_dz", "rec_dyaw_deg"):
        f[k] = _u(rng, ranges[k])
    cfg["tray"]["pos"] = [cfg["tray"]["pos"][0] + f["tray_dx"], cfg["tray"]["pos"][1] + f["tray_dy"],
                          cfg["tray"]["pos"][2] + f["tray_dz"]]
    cfg["tray"]["rpy"] = [0.0, 0.0, cfg["tray"]["rpy"][2] + f["tray_dyaw_deg"]]
    if tgt["path"]:     # the last control point leads into the connector: follow the tray
        last = tgt["path"][-1]
        tgt["path"][-1] = [last[0] + f["tray_dx"], last[1] + f["tray_dy"], last[2] + f["tray_dz"]]
    cfg["receptacle"]["pos"] = [cfg["receptacle"]["pos"][0] + f["rec_dx"], cfg["receptacle"]["pos"][1] + f["rec_dy"],
                                cfg["receptacle"]["pos"][2] + f["rec_dz"]]
    cfg["receptacle"]["rpy"] = [0.0, 0.0, cfg["receptacle"]["rpy"][2] + f["rec_dyaw_deg"]]
    E = math.exp(_u(rng, [math.log(ranges["cable_E"][0]), math.log(ranges["cable_E"][1])]))
    f["cable_E"] = E
    tgt["youngs_modulus"] = E
    tgt["shear_modulus"] = E / 3.0
    f["cable_density"] = _u(rng, ranges["cable_density"])
    tgt["density"] = f["cable_density"]
    f["rec_clearance"] = _u(rng, ranges["rec_clearance"])
    cfg["receptacle"]["clearance"] = f["rec_clearance"]
    f["connector_mass"] = _u(rng, ranges["connector_mass"])
    cfg["connector"]["mass"] = f["connector_mass"]
    n_rocks = int(rng.integers(ranges["rocks"][0], ranges["rocks"][1] + 1))
    f["rocks"] = n_rocks
    for i in range(n_rocks):       # clutter on the sea floor, away from the arm's workspace and the cables
        side = rng.choice([-1.0, 1.0])
        cfg["props"].append({"name": f"layout_rock_{i}", "type": "ellipsoid",
                             "pos": [_u(rng, [0.75, 1.15]), side * _u(rng, [0.55, 0.9]), 0.04],
                             "rpy": [0.0, 0.0, _u(rng, [0, 180])],
                             "size": [_u(rng, [0.05, 0.1]), _u(rng, [0.04, 0.08]), _u(rng, [0.03, 0.06])],
                             "color": [0.3, 0.3, 0.28, 1.0], "friction": 0.8})
    f["mirrored"] = bool(rng.random() < float(ranges["mirror_prob"]))
    if f["mirrored"]:
        _mirror(cfg)
    return cfg, f


def pool(split: str) -> list[Path]:
    """Accepted layouts of a split (listed in its manifest)."""
    man = LAYOUT_DIR / split / "manifest.json"
    if not man.exists():
        return []
    data = json.loads(man.read_text(encoding="utf-8"))
    return [LAYOUT_DIR / split / e["file"] for e in data.get("layouts", []) if e.get("accepted")]


class LayoutPoolEnv(gym.Env):
    """One gym env over a pool of layouts. A seeded reset picks layout `seed % n` (every layout equally
    often, the same one for the same seed); an unseeded reset (training) picks a random one.

    shard=(i, n): this env only uses every n-th layout starting at i, so that parallel training envs share
    the pool between them instead of each loading all of it (a loaded layout takes about 170 MB).
    max_loaded: keep at most this many layouts in memory (least recently used ones are dropped)."""

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self, split: str, shard: tuple[int, int] | None = None, max_loaded: int | None = None, **env_kwargs):
        from .env import CableInsertionEnv
        from .scene import model_dir_for_scene
        self.split = split
        self.paths = pool(split)
        if not self.paths:
            raise FileNotFoundError(f"no accepted layouts in {LAYOUT_DIR / split} - run: python layouts.py --split {split}")
        self.members = list(range(len(self.paths)))
        if shard:
            self.members = self.members[shard[0] % shard[1]::shard[1]] or self.members
        self.max_loaded = max_loaded
        self._kw = {k: v for k, v in env_kwargs.items() if k not in ("model_dir", "seed")}
        self._make = lambda p: CableInsertionEnv(model_dir=model_dir_for_scene(p), **self._kw)
        self._envs: dict[int, CableInsertionEnv] = {}
        self._rng = np.random.default_rng(env_kwargs.get("seed"))
        self._pending = {}
        self._bad = set()
        self.idx = self.members[0]
        self.env = self._get(self.idx)
        self.action_space = self.env.action_space
        self.observation_space = self.env.observation_space
        self.render_mode = self.env.render_mode

    def _get(self, i: int):
        if i in self._envs:
            self._envs[i] = self._envs.pop(i)                 # most recently used last
        else:
            self._envs[i] = self._make(self.paths[i])
            for k, v in self._pending.items():                # settings applied to earlier layouts
                getattr(self._envs[i], k)(*v)
            while self.max_loaded and len(self._envs) > self.max_loaded:
                self._envs.pop(next(iter(self._envs))).close()
        return self._envs[i]

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.idx = self.members[seed % len(self.members)]
        else:
            self.idx = int(self._rng.choice(self.members))
            seed = int(self._rng.integers(2 ** 31))           # training: reproducible for a given --seed
        obs = None
        for _ in range(len(self.paths)):
            if self.idx not in self._bad:
                for attempt in range(3):
                    try:
                        self.env = self._get(self.idx)
                        obs, info = self.env.reset(seed=seed, options=options)
                        break
                    except FloatingPointError as exc:
                        # a cable that does not settle numerically (seen on Windows): load the layout again
                        err = exc
                        dead = self._envs.pop(self.idx, None)
                        if dead is not None:
                            dead.close()
                        print(f"  (layout {self.paths[self.idx].stem}: settle diverged, reloading)", flush=True)
                if obs is not None:
                    break
                print(f"  WARNING: layout {self.paths[self.idx].stem} does not settle ({err}); using the next one", flush=True)
                self._bad.add(self.idx)
            self.idx = (self.idx + 1) % len(self.paths)
        if obs is None:
            raise FloatingPointError(f"no layout of the {self.split} pool settles")
        info["layout"] = self.paths[self.idx].stem
        return obs, info

    def step(self, action):
        obs, r, te, tr, info = self.env.step(action)
        info["layout"] = self.paths[self.idx].stem
        return obs, r, te, tr, info

    def set_disturbances(self, *args):
        self._pending["set_disturbances"] = args
        for e in self._envs.values():
            e.set_disturbances(*args)

    def set_dist_mix(self, *args):                 # curriculum: change the per-episode disturbance mix
        self._pending["set_dist_mix"] = args
        for e in self._envs.values():
            e.set_dist_mix(*args)

    def set_profile_choices(self, *args):          # curriculum: change the per-episode profile mix while training
        self._pending["set_profile_choices"] = args
        for e in self._envs.values():
            e.set_profile_choices(*args)

    def render(self):
        return self.env.render()

    def watch(self, *a, **k):
        return self.env.watch(*a, **k)

    def close(self):
        for e in self._envs.values():
            e.close()

    def __getattr__(self, name):      # physics, controller, dist, ... of the current layout
        if name.startswith("_") or name in ("env", "paths", "split", "idx"):
            raise AttributeError(name)
        return getattr(self.__dict__["env"], name)


def make_env(layouts: str | None = None, **kwargs):
    """CableInsertionEnv for one scene, or a LayoutPoolEnv over a layout pool (layouts = split name)."""
    if layouts:
        return LayoutPoolEnv(layouts, **kwargs)
    from .env import CableInsertionEnv
    return CableInsertionEnv(**kwargs)


def reference_scene() -> dict:
    return load_scene(ROOT / "config" / "scenes" / "s01_reference.yaml")
