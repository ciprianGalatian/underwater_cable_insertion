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

"""Make the scene variations.

    python layouts.py --list                  how many layouts each pool has
    python layouts.py --split test --n 12     sample layouts until 12 are accepted
    python layouts.py --standard              rebuild the 14 standard scenes from config/scene.yaml

A sampled layout is kept only if it passes the scene checks and the baseline solves it in calm water
on --tries seeds.
"""
import argparse
import copy
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor

import sim  # noqa: F401  sets one maths thread per process; must come before numpy
import numpy as np

from sim.config import ROOT, load_scene, save_scene
from sim.layouts import LAYOUT_DIR, SEED_BLOCK, SPLITS, _mirror, layout_config, reference_scene, sample_layout

SCENES_DIR = ROOT / "config" / "scenes"


def _target(cfg):
    return next(c for c in cfg["cables"] if c["name"] == cfg["task"]["target_cable"])


def _clutter(c):
    base = {"radius": 0.006, "density": 1500.0, "damping": 0.002, "segment_length": 0.05, "friction": 0.7}
    c["cables"] += [
        {**base, "name": "scenery_cable_1", "anchor": {"type": "free", "pos": [0.4, -0.82, 0.007], "direction": [1.0, 0.2, 0.0]},
         "path": [[0.58, -0.8, 0.007], [0.74, -0.88, 0.007]], "end": [0.92, -0.95, 0.007], "radius": 0.007,
         "youngs_modulus": 5.0e6, "shear_modulus": 2.0e6, "color": [0.15, 0.35, 0.75, 1.0]},
        {**base, "name": "scenery_cable_2", "anchor": {"type": "fixed", "pos": [1.26, -0.4, 0.007], "direction": [-1.0, 0.0, 0.0]},
         "path": [[1.05, -0.44, 0.007]], "end": [0.8, -0.47, 0.007], "radius": 0.005,
         "youngs_modulus": 1.0e8, "shear_modulus": 4.0e7, "color": [0.2, 0.2, 0.22, 1.0]}]
    rock = {"friction": 0.8}
    c["props"] += [
        {**rock, "name": "rock_2", "type": "ellipsoid", "pos": [0.62, 0.58, 0.05], "rpy": [0, 0, -30], "size": [0.12, 0.08, 0.07], "color": [0.33, 0.31, 0.28, 1.0]},
        {**rock, "name": "rock_3", "type": "sphere", "pos": [0.4, -0.55, 0.06], "rpy": [0, 0, 0], "size": [0.07, 0.07, 0.07], "color": [0.28, 0.29, 0.27, 1.0]},
        {**rock, "name": "pipe", "type": "cylinder", "pos": [0.95, 0.72, 0.06], "rpy": [0, 90, 0], "size": [0.06, 0.3, 0.06], "color": [0.55, 0.45, 0.3, 1.0]},
        {**rock, "name": "debris_box", "type": "box", "pos": [0.3, 0.5, 0.04], "rpy": [0, 0, 20], "size": [0.06, 0.04, 0.04], "color": [0.35, 0.35, 0.38, 1.0]}]


def _path(c, pts, settle=None):
    _target(c)["path"] = [list(p) for p in pts]
    if settle:
        c["simulation"]["settle_time"] = settle


# each standard scene changes one thing of the reference scene
STANDARD = [
    ("s01_reference", "reference", lambda c: None),
    ("s02_soft_cable", "very soft cable (E 3e6 Pa)",
     lambda c: _target(c).update(youngs_modulus=3.0e6, shear_modulus=1.0e6, color=[0.95, 0.55, 0.1, 1.0])),
    ("s03_stiff_cable", "stiff cable (E 7e7 Pa)",
     lambda c: _target(c).update(youngs_modulus=7.0e7, shear_modulus=2.5e7, color=[0.55, 0.45, 0.1, 1.0])),
    ("s04_heavy_cable", "thick, dense cable",
     lambda c: _target(c).update(radius=0.008, density=1800.0, youngs_modulus=2.0e7, shear_modulus=7.0e6)),
    ("s05_long_slack_cable", "long cable with a big slack loop",
     lambda c: _path(c, [[0.44, 0.0, 0.012], [0.56, 0.08, 0.012], [0.52, 0.22, 0.012], [0.38, 0.24, 0.012],
                         [0.34, 0.10, 0.03], [0.40, -0.04, 0.10], [0.41, -0.13, 0.22], [0.40, -0.13, 0.36]], 3.5)),
    ("s06_short_cable", "short cable that pulls back",
     lambda c: _path(c, [[0.44, 0.0, 0.012], [0.46, -0.06, 0.03], [0.41, -0.12, 0.20], [0.40, -0.13, 0.36]])),
    ("s07_receptacle_high", "receptacle 8 cm higher, 4 cm further out", lambda c: c["receptacle"].update(pos=[0.66, 0.13, 0.52])),
    ("s08_receptacle_low", "receptacle 5 cm lower", lambda c: c["receptacle"].update(pos=[0.62, 0.15, 0.39])),
    ("s09_receptacle_angled", "receptacle turned 25 deg",
     lambda c: c["receptacle"].update(pos=[0.64, 0.15, 0.44], rpy=[0.0, 0.0, -25.0])),
    ("s10_tray_rotated", "tray turned 30 deg", lambda c: c["tray"].update(pos=[0.62, -0.17, 0.41], rpy=[0.0, 0.0, -30.0])),
    ("s11_mirrored", "tray and receptacle swapped sides", _mirror),
    ("s12_tight_clearance", "0.5 mm clearance in the receptacle",
     lambda c: (c["receptacle"].update(clearance=0.0005), c["tray"].update(clearance=0.002))),
    ("s13_heavy_connector", "connector twice as heavy", lambda c: c["connector"].update(mass=0.6)),
    ("s14_cluttered", "rocks, a pipe and extra cables around", _clutter),
]


def make_standard():
    ref = load_scene(ROOT / "config" / "scene.yaml")
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    for name, desc, change in STANDARD:
        cfg = copy.deepcopy(ref)
        change(cfg)
        path = SCENES_DIR / f"{name}.yaml"
        save_scene(cfg, path)
        path.write_text(f"# {name}: {desc}\n" + path.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"  {path.name}  {desc}")


def try_layout(job):
    from sim.checks import physics_checks, static_checks
    from sim.episodes import run_episode
    from sim.env import CableInsertionEnv
    from sim.scene import model_dir_for_scene
    split, k, tries = job["split"], job["k"], job["tries"]
    cfg, factors = sample_layout(reference_scene(), layout_config()["ranges"][job["ranges"]],
                                 np.random.default_rng(SEED_BLOCK[split] + k))
    name = f"{split}_{k:03d}"
    path = LAYOUT_DIR / split / f"{name}.yaml"
    save_scene(cfg, path)
    path.write_text(f"# {name}: " + ", ".join(f"{a}={round(b, 4) if isinstance(b, float) else b}"
                                               for a, b in factors.items()) + "\n" + path.read_text(encoding="utf-8"),
                    encoding="utf-8")
    entry = {"file": path.name, "sample": k, "factors": factors, "accepted": False}
    t0 = time.time()
    try:
        env = CableInsertionEnv(model_dir=model_dir_for_scene(path), disturbances="none")
        env.reset(seed=0)
        bad = [c for c in static_checks(env) + physics_checks(env) if not c.ok and not c.warn_only]
        if bad:
            entry["reason"] = "checks: " + "; ".join(c.name for c in bad)
        else:
            fails = [s for s in range(tries) if not run_episode(env, s)["success"]]
            entry["accepted"] = not fails
            if fails:
                entry["reason"] = f"baseline fails in calm water on {len(fails)}/{tries} seeds"
        env.close()
    except Exception as exc:
        entry["reason"] = f"error: {exc}"
    entry["seconds"] = round(time.time() - t0, 1)
    if not entry["accepted"]:
        path.unlink(missing_ok=True)
        shutil.rmtree(ROOT / "model_eval" / name, ignore_errors=True)
    return entry


def generate(split, n, workers, tries):
    d = LAYOUT_DIR / split
    d.mkdir(parents=True, exist_ok=True)
    man_path = d / "manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {"split": split, "layouts": []}
    man["ranges"] = "train" if split in ("train", "val") else "test"
    k = max([e["sample"] for e in man["layouts"]], default=-1) + 1
    with ProcessPoolExecutor(workers) as ex:
        while sum(e["accepted"] for e in man["layouts"]) < n and k < 20 * n + 20:
            need = n - sum(e["accepted"] for e in man["layouts"])
            batch = [{"split": split, "k": k + i, "ranges": man["ranges"], "tries": tries} for i in range(max(need, workers))]
            k += len(batch)
            for e in ex.map(try_layout, batch):
                man["layouts"].append(e)
                print(f"  {split}_{e['sample']:03d}: {'kept' if e['accepted'] else 'rejected, ' + e.get('reason', '')}")
            man_path.write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(f"{split}: {sum(e['accepted'] for e in man['layouts'])} layouts")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="all", help="train | val | test | all")
    ap.add_argument("--n", type=int, default=None, help="layouts wanted (default: count in task.yaml)")
    ap.add_argument("--tries", type=int, default=3, help="calm-water seeds the baseline must solve")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--standard", action="store_true", help="rebuild the standard scenes s01-s14")
    args = ap.parse_args()
    if args.standard:
        make_standard()
        return
    cfg = layout_config()
    if args.list:
        for s in SPLITS:
            m = LAYOUT_DIR / s / "manifest.json"
            data = json.loads(m.read_text(encoding="utf-8")) if m.exists() else {"layouts": []}
            print(f"{s:5s}: {sum(e['accepted'] for e in data['layouts'])} layouts")
        return
    for s in (SPLITS if args.split == "all" else [args.split]):
        generate(s, args.n or int(cfg["count"][s]), args.workers, args.tries)


if __name__ == "__main__":
    main()
