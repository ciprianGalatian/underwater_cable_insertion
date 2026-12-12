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

"""Shared helpers for the scripts: pick a scene, build an env, run an episode, summarise, record."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

from .config import ROOT

SCENES_DIR = ROOT / "config" / "scenes"
LAYOUTS_DIR = ROOT / "config" / "layouts"
VIDEO_DIR = ROOT / "outputs" / "videos"


def resolve_scene(name: str | None) -> Path | None:
    """'s09' -> config/scenes/s09_*.yaml, 'test_004' -> config/layouts/test/test_004.yaml, a path -> that file, None /
    'reference' -> the reference scene (config/scene.yaml)."""
    if not name or name == "reference":
        return None
    p = Path(name)
    if p.exists():
        return p
    hits = sorted(SCENES_DIR.glob(f"{name}*.yaml"))
    if hits:
        return hits[0]
    split = name.split("_")[0]
    p = LAYOUTS_DIR / split / f"{name}.yaml"
    if p.exists():
        return p
    raise SystemExit(f"scene '{name}' not found (use s01..s14, a layout like test_004, or a YAML path)")


def make_env(scene=None, layouts=None, **kw):
    """One scene (name or path), a layout pool ('train' / 'val' / 'test'), or the reference scene."""
    from .env import CableInsertionEnv
    from .layouts import make_env as pool_env
    if layouts:
        return pool_env(layouts, **kw)
    kw.pop("shard", None)
    kw.pop("max_loaded", None)
    path = resolve_scene(scene)
    if path is not None:
        from .scene import model_dir_for_scene
        kw["model_dir"] = model_dir_for_scene(path)
    return CableInsertionEnv(**kw)


def run_episode(env, seed, policy=None, render=False, watch: float = 0.0):
    obs, info = env.reset(seed=seed)
    while True:
        a = np.zeros(env.action_space.shape) if policy is None else policy.predict(obs, deterministic=True)[0]
        obs, _, term, trunc, info = env.step(a)
        if term or trunc or (render and not env.viewer_running()):
            break
    if render and watch:
        env.watch(watch, None if policy is None else (lambda o: policy.predict(o, deterministic=True)[0]))
    return info


def episode_row(seed, info, env, controller="classical", **extra) -> dict:
    st = info.get("stability", {})
    return {**extra, "controller": controller, "seed": seed, "layout": info.get("layout", ""),
            "success": int(info["success"]), "failure_reason": info["failure_reason"] or "",
            "t": round(info["t"], 3), "gt_lateral_mm": 1000 * info.get("gt_lateral", float("nan")),
            "gt_angle_deg": info.get("gt_angle_deg", float("nan")), "max_socket_force": info["max_socket_force"],
            "max_penetration_mm": 1000 * info["max_penetration"], "control_effort": info["control_effort"],
            "residual_effort": info["residual_effort"], "mean_track_err_mm": 1000 * info["track_err_sum"] / max(1, env.steps),
            "stability": st.get("class", ""), "stability_arm": st.get("class_arm", ""),
            "stability_vehicle": st.get("class_vehicle", ""), "stability_reasons": "+".join(st.get("reasons", [])),
            "disturbances": "+".join(info.get("disturbances", {}).get("enabled", [])) or "none",
            # progress through the task and alignment quality (secondary metrics)
            "max_phase": info.get("max_phase", ""),
            **{f"m_{m}": int(m in info.get("milestones", [])) for m in ("grasped", "lifted", "entered", "seated")},
            "align_converged": "" if info.get("align_converged") is None else int(info["align_converged"]),
            "align_time_s": "" if info.get("align_time") is None else round(info["align_time"], 3),
            "insert_lat_mm": "" if info.get("insert_start_lateral") is None else round(1000 * info["insert_start_lateral"], 3),
            "insert_ang_deg": "" if info.get("insert_start_angle_deg") is None else round(info["insert_start_angle_deg"], 3)}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def failures(rows, n=3) -> str:
    c = {}
    for r in rows:
        if r["failure_reason"]:
            c[r["failure_reason"]] = c.get(r["failure_reason"], 0) + 1
    return ", ".join(f"{k} x{v}" for k, v in sorted(c.items(), key=lambda kv: -kv[1])[:n])


def summary(rows) -> str:
    n, k = len(rows), sum(r["success"] for r in rows)
    lo, hi = wilson(k, n)
    s = f"success {k}/{n} ({100*k/max(n,1):.0f} %, 95 % CI {100*lo:.0f}-{100*hi:.0f} %)"
    f = failures(rows, 4)
    return s + (f"   failures: {f}" if f else "")


# video (off-screen, no display needed)
def has_display() -> bool:
    return not sys.platform.startswith("linux") or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def render_mode(args) -> tuple[str | None, Path | None]:
    """--record [DIR] writes MP4s; --render without a display (SSH) records instead of failing."""
    if getattr(args, "record", None):
        return "record", Path(args.record)
    if getattr(args, "render", False) and not has_display():
        print(f"No display: recording videos to {VIDEO_DIR} instead of opening the viewer.")
        args.render = False
        return "record", VIDEO_DIR
    return ("human" if getattr(args, "render", False) else None), None


def video_path(folder: Path, *parts) -> Path:
    name = "_".join(str(p).replace(",", "+").replace("/", "-") for p in parts if p not in (None, ""))
    return Path(folder) / f"{name}.mp4"


def finish_video(env):
    out = env.stop_recording()
    if out:
        print(f"  video: {out[0]}")
