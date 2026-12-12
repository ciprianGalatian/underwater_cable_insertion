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

"""Loading / saving of the YAML scene and task configuration with safe defaults."""
from __future__ import annotations

import os
import copy
import re
from pathlib import Path
from typing import Any

import yaml


class _Loader(yaml.SafeLoader):
    """SafeLoader that also reads 3e7 / 3.0e7 as floats (plain YAML 1.1 would return strings)."""


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
    |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
    |\.[0-9_]+(?:[eE][-+]?[0-9]+)?
    |[-+]?\.(?:inf|Inf|INF)
    |\.(?:nan|NaN|NAN))$""", re.X),
    list("-+0123456789."))

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
SCENE_YAML = CONFIG_DIR / "scene.yaml"
TASK_YAML = CONFIG_DIR / "task.yaml"
if os.environ.get("CABLE_TASK"):                 # e.g. CABLE_TASK=config/task_ppo_all.yaml (relative to the project)
    _t = Path(os.environ["CABLE_TASK"])
    TASK_YAML = _t if _t.is_absolute() else ROOT / _t
MODEL_DIR = ROOT / "model"

SCENE_DEFAULTS: dict[str, Any] = {
    "simulation": {"timestep": 0.002, "control_hz": 50, "settle_time": 2.0},
    "water": {"enabled": True, "density": 1025.0, "viscosity": 0.0011, "current": [0.0, 0.0, 0.0]},
    "seafloor": {"size": [3.0, 3.0], "friction": 0.8},
    "robot": {
        "base_pos": [0.0, 0.0, 0.45],
        "base_rpy": [0.0, 0.0, 0.0],
        "uuv_hull": {"size": [0.35, 0.30, 0.15], "offset": [-0.10, 0.0, -0.152]},
        "arm_buoyancy_ratio": 0.90,
        "gripper": {"max_opening": 0.080, "grip_force": 40.0, "pad_friction": 1.2, "pad_length": 0.044, "mass": 0.85},
    },
    "cameras": {
        "hull_camera": {"pos": [0.27, -0.13, 0.12], "look_at": [0.54, 0.0, 0.03], "fovy": 62.0,
                        "resolution": [640, 480]},
        "wrist_camera": {"pos": [-0.010, 0.068, 0.040], "look_at": [-0.20, 0.0, 0.105], "fovy": 70.0,
                         "resolution": [640, 480]},
    },
    "connector": {
        "housing_size": [0.050, 0.024, 0.020],
        "nose_size": [0.095, 0.016, 0.016],
        "boot_length": 0.030,
        "boot_radius": 0.008,
        "mass": 0.30,
        "friction": 0.6,
    },
    "tray": {"pos": [0.60, -0.13, 0.42], "rpy": [0.0, 0.0, 180.0], "clearance": 0.003},
    "receptacle": {
        "pos": [0.48, 0.13, 0.44], "rpy": [0.0, 0.0, 180.0], "clearance": 0.0010, "depth": 0.060,
        "funnel_depth": 0.016, "funnel_extra": 0.012, "face_half": 0.036, "friction": 0.4,
    },
    "junction_box": {"pos": [1.36, 0.0, 0.16], "size": [0.10, 0.50, 0.16]},
    "cables": [],
    "props": [],
    "task": {"target_cable": None},
}

CABLE_DEFAULTS: dict[str, Any] = {
    "name": "cable",
    "anchor": {"type": "fixed", "pos": [1.26, 0.0, 0.10], "direction": [-1.0, 0.0, 0.0]},
    "path": [],
    "end": [0.9, 0.0, 0.007],
    "radius": 0.006,
    "density": 1600.0,
    "youngs_modulus": 3.0e7,
    "shear_modulus": 1.0e7,
    "damping": 0.002,
    "segment_length": 0.05,
    "friction": 0.7,
    "color": [0.2, 0.2, 0.2, 1.0],
}

PROP_DEFAULTS: dict[str, Any] = {
    "name": "prop",
    "type": "box",
    "pos": [1.0, -0.6, 0.05],
    "rpy": [0.0, 0.0, 0.0],
    "size": [0.05, 0.05, 0.05],
    "color": [0.4, 0.4, 0.4, 1.0],
    "friction": 0.8,
}

TASK_DEFAULTS: dict[str, Any] = {}  # filled by task.yaml (see controller / env for keys)

STIFFNESS_PRESETS = {
    "very_soft": 1.0e6,
    "soft": 5.0e6,
    "medium": 3.0e7,
    "stiff": 2.0e8,
    "very_stiff": 5.0e8,
}


def deep_merge(base: dict, override: dict | None) -> dict:
    out = copy.deepcopy(base)
    if not override:
        return out
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def normalize_scene(raw: dict | None, check: bool = True) -> dict:
    cfg = deep_merge(SCENE_DEFAULTS, raw or {})
    cfg["cables"] = [deep_merge(CABLE_DEFAULTS, c) for c in (cfg.get("cables") or [])]
    cfg["props"] = [deep_merge(PROP_DEFAULTS, p) for p in (cfg.get("props") or [])]
    names = [c["name"] for c in cfg["cables"]] + [p["name"] for p in cfg["props"]]
    if len(names) != len(set(names)):
        raise ValueError(f"Cable/prop names must be unique, got {names}")
    target = cfg["task"].get("target_cable")
    connector_cables = [c["name"] for c in cfg["cables"] if c.get("end") == "connector"]
    if target is None and connector_cables:
        target = connector_cables[0]
    if target is not None:
        if target not in [c["name"] for c in cfg["cables"]]:
            raise ValueError(f"task.target_cable={target!r} is not one of the cables")
        for c in cfg["cables"]:  # exactly the target cable carries the connector
            if c["name"] == target:
                c["end"] = "connector"
            elif c.get("end") == "connector":
                raise ValueError(f"Only the target cable can end in the connector; fix cable {c['name']!r}")
    cfg["task"]["target_cable"] = target
    if check:
        _check_ranges(cfg)
    return cfg


def _check_ranges(cfg: dict) -> None:
    """Reject physically meaningless values (they make the simulation blow up instead of failing clearly)."""
    errs = []

    def need(cond, msg):
        if not cond:
            errs.append(msg)

    def pos(v, name):
        need(isinstance(v, (int, float)) and v > 0, f"{name} must be > 0 (got {v})")

    def nonneg(v, name):
        need(isinstance(v, (int, float)) and v >= 0, f"{name} must be >= 0 (got {v})")

    sim = cfg["simulation"]
    pos(sim["timestep"], "simulation.timestep")
    pos(sim["control_hz"], "simulation.control_hz")
    nonneg(sim.get("settle_time", 0.0), "simulation.settle_time")
    nonneg(cfg["water"]["density"], "water.density")
    nonneg(cfg["water"]["viscosity"], "water.viscosity")
    nonneg(cfg["seafloor"]["friction"], "seafloor.friction")
    rb = cfg["robot"]
    need(0.0 <= rb["arm_buoyancy_ratio"] <= 1.5, f"robot.arm_buoyancy_ratio must be in [0, 1.5] (got {rb['arm_buoyancy_ratio']})")
    for k in ("max_opening", "grip_force", "pad_length", "mass"):
        pos(rb["gripper"][k], f"robot.gripper.{k}")
    nonneg(rb["gripper"]["pad_friction"], "robot.gripper.pad_friction")
    for v in rb["uuv_hull"]["size"]:
        pos(v, "robot.uuv_hull.size")
    con = cfg["connector"]
    for k in ("housing_size", "nose_size"):
        for v in con[k]:
            pos(v, f"connector.{k}")
    for k in ("boot_length", "boot_radius", "mass"):
        pos(con[k], f"connector.{k}")
    nonneg(con["friction"], "connector.friction")
    nonneg(cfg["tray"]["clearance"], "tray.clearance")
    rec = cfg["receptacle"]
    nonneg(rec["clearance"], "receptacle.clearance")
    for k in ("depth", "face_half"):
        pos(rec[k], f"receptacle.{k}")
    for k in ("funnel_depth", "funnel_extra", "friction"):
        nonneg(rec[k], f"receptacle.{k}")
    for v in cfg["junction_box"]["size"]:
        pos(v, "junction_box.size")
    for c in cfg["cables"]:
        n = f"cable {c['name']!r}"
        for k in ("radius", "density", "youngs_modulus", "shear_modulus", "segment_length"):
            pos(c[k], f"{n}: {k}")
        nonneg(c["damping"], f"{n}: damping")
        nonneg(c["friction"], f"{n}: friction")
    for pr in cfg["props"]:
        for v in pr["size"]:
            pos(v, f"prop {pr['name']!r}: size")
        nonneg(pr.get("friction", 0.8), f"prop {pr['name']!r}: friction")
    if errs:
        raise ValueError("Invalid scene values:\n  " + "\n  ".join(errs))


def load_scene(path: str | Path | None = None, check: bool = True) -> dict:
    path = Path(path) if path else SCENE_YAML
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.load(f, Loader=_Loader) or {}
    return normalize_scene(raw, check=check)


SCENE_HEADER = """# Units: m, kg, s, Pa, degrees. World origin on the sea floor below the vehicle, +x forward, +z up.
"""


def _round(obj: Any) -> Any:
    if isinstance(obj, float):
        return float(f"{obj:.6g}")
    if isinstance(obj, (list, tuple)):
        return [_round(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    try:  # numpy scalars
        import numpy as np
        if isinstance(obj, np.generic):
            return _round(obj.item())
    except Exception:  # pragma: no cover
        pass
    return obj


def save_scene(cfg: dict, path: str | Path | None = None) -> Path:
    path = Path(path) if path else SCENE_YAML
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(_round(cfg), sort_keys=False, default_flow_style=None, width=100)
    tmp = path.with_suffix(".yaml.tmp")
    tmp.write_text(SCENE_HEADER + text, encoding="utf-8")
    tmp.replace(path)
    return path


def load_task(path: str | Path | None = None) -> dict:
    path = Path(path) if path else TASK_YAML
    with open(path, "r", encoding="utf-8") as f:
        task = yaml.load(f, Loader=_Loader) or {}
    # CABLE_TASK_OVERLAY=config/<overlay>.yaml[,more.yaml]: merged on top of the task file (optional)
    for o in filter(None, os.environ.get("CABLE_TASK_OVERLAY", "").split(",")):
        op = Path(o) if Path(o).is_absolute() else ROOT / o
        with open(op, "r", encoding="utf-8") as f:
            task = deep_merge(task, yaml.load(f, Loader=_Loader) or {})
    return task
