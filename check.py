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

"""Check that a scene is usable: physics sanity, task feasibility, cable vs beam theory, one calm episode.

    python check.py                      reference scene
    python check.py --scene s03          a standard scene or layout
    python check.py --disturbances       also check the disturbance physics against analytic results (~1 min)
"""
import argparse
import sys

from sim.checks import beam_check, physics_checks, run_all, static_checks
from sim.episodes import make_env, run_episode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", default=None)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--disturbances", action="store_true")
    args = ap.parse_args()

    env = make_env(args.scene, disturbances="none")
    env.reset(seed=0)
    checks = static_checks(env) + physics_checks(env) + [beam_check()]
    for c in checks:
        print(c.line())
    bad = [c.name for c in checks if not c.ok and not c.warn_only]
    if args.disturbances:
        for name, ok, msg in run_all():
            print(f"[{'PASS' if ok else 'FAIL'}] disturbance physics / {name}: {msg}")
            if not ok:
                bad.append(name)

    ok = 0
    for seed in range(args.episodes):
        info = run_episode(env, seed)
        ok += info["success"]
        print(f"calm episode, seed {seed}: {'OK' if info['success'] else 'FAIL ' + info['failure_reason']}")
    if bad or ok < args.episodes:
        print("\nScene NOT ready.")
        sys.exit(1)
    print("\nScene ready.")


if __name__ == "__main__":
    main()
