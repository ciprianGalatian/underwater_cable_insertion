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

"""Run the baseline controller and see what happens.

    python run.py                                   one calm episode, reference scene
    python run.py --render --view hull              watch it through the hull camera
    python run.py --scene s09 --disturbances all    a standard scene with all disturbances
    python run.py --scene test_004 --profile train  a test layout with training randomisation
    python run.py --scenes                          every standard scene, calm water
    python run.py --disturbances each               every disturbance alone, one after another
    python run.py --record --view hull              save MP4s to outputs/videos (no display needed)
"""
import argparse
import csv
from pathlib import Path

from sim.disturbances import ALL
from sim.episodes import (SCENES_DIR, episode_row, finish_video, make_env, render_mode, run_episode, summary,
                          video_path)


def run(args, scene, disturbances, mode, rec_dir):
    env = make_env(scene, randomization=args.profile, disturbances=disturbances, disturbance_scale=args.scale,
                   estimator=args.estimator, render_mode=mode,
                   render_camera="hull_camera" if args.view == "hull" else None)
    env.render_speed = args.speed
    rows = []
    try:
        for seed in range(args.seed, args.seed + args.episodes):
            if rec_dir:
                env.start_recording(video_path(rec_dir, scene or "reference", disturbances, args.profile,
                                               f"seed{seed}", args.view))
            info = run_episode(env, seed, render=mode is not None, watch=args.watch)
            finish_video(env)
            rows.append(episode_row(seed, info, env, scene=scene or "reference", set=disturbances))
            r = rows[-1]
            print(f"  {scene or 'reference'} | {disturbances} | seed {seed}: "
                  f"{'OK' if r['success'] else 'FAIL ' + r['failure_reason']}  ({r['t']:.1f} s, {r['stability']})",
                  flush=True)
            if mode == "human" and not env.viewer_running():
                break
    finally:
        env.close()
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", default=None, help="s01..s14, a layout (test_004), or a YAML path")
    ap.add_argument("--scenes", action="store_true", help="run every standard scene")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--profile", default="nominal", help="nominal | train | ood")
    ap.add_argument("--disturbances", default="none", help="none | all | uuv | arm | object | a,b | each")
    ap.add_argument("--scale", type=float, default=1.0, help="severity of the variable disturbances")
    ap.add_argument("--estimator", default=None, help="camera_perfect (default) | camera_noisy | oracle_3d")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--view", default="free", choices=["free", "hull"])
    ap.add_argument("--speed", type=float, default=1.0, help="viewer speed (0.5 = slow motion)")
    ap.add_argument("--watch", type=float, default=5.0, help="seconds to keep the viewer running after the end")
    ap.add_argument("--record", nargs="?", const="outputs/videos", default=None, metavar="DIR")
    ap.add_argument("--csv", type=Path, default=None, help="write one row per episode")
    args = ap.parse_args()

    mode, rec_dir = render_mode(args)
    scenes = [p.stem for p in sorted(SCENES_DIR.glob("*.yaml"))] if args.scenes else [args.scene]
    sets = list(ALL) if args.disturbances == "each" else [args.disturbances]
    rows = []
    for sc in scenes:
        for d in sets:
            rows += run(args, sc, d, mode, rec_dir)
    print("\n" + summary(rows))
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
