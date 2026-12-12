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

"""Re-apply the acceptance rule of the test layouts with the CURRENT code: a layout belongs to the test set only if
the baseline solves it in calm water (layouts.py applied this rule when the layouts were made, with the code of
that day). The rule looks at the baseline only, never at a residual policy, so it cannot favour the residual.
In calm water with nominal placement an episode does not depend on the seed, so one episode per layout decides
(two seeds are run as a check).

    python check_test_layouts.py            -> config/layouts/test/excluded.json (read by stats.py, metrics.py and
                                               ablation_report.py: episodes on excluded layouts are left out)
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "config" / "layouts" / "test" / "excluded.json"


def run(seed):
    sys.path.insert(0, str(ROOT))
    from sim.episodes import make_env, run_episode
    env = make_env(None, "test", randomization="nominal", residual=False, disturbances="none", seed=seed)
    info = run_episode(env, seed, None)
    env.close()
    return seed, info.get("layout", ""), bool(info["success"]), info["failure_reason"] or ""


def main():
    from sim.layouts import pool
    n = len(pool("test"))
    seeds = [10000 + i for i in range(2 * n)]                  # every layout twice (seed % n = layout)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(len(seeds), 24)) as ex:
        res = list(ex.map(run, seeds))
    by = {}
    for seed, lay, ok, why in res:
        by.setdefault(lay, []).append((seed, ok, why))
    excluded = {lay: "; ".join(f"seed {s}: {w}" for s, ok, w in v if not ok)
                for lay, v in sorted(by.items()) if not all(ok for _, ok, _ in v)}
    for lay, v in sorted(by.items()):
        print(f"  {lay}: " + ", ".join("solved" if ok else f"FAILS ({w})" for _, ok, w in v))
    OUT.write_text(json.dumps({"rule": "the baseline must solve the layout in calm water (current code)",
                               "checked": time.strftime("%Y-%m-%d %H:%M"), "layouts": sorted(by),
                               "excluded": excluded}, indent=1), encoding="utf-8")
    print(f"{len(by) - len(excluded)} of {len(by)} test layouts kept; excluded: {', '.join(excluded) or 'none'}"
          f"  ({time.time() - t0:.0f} s) -> {OUT}")


if __name__ == "__main__":
    main()
