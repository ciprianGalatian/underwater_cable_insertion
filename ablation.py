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

"""Evaluation-time ablations of a trained residual policy (no retraining): the trained actor runs unchanged and
one part of what it sees or does is removed. Used by evaluate.py as  --model models/Narrow1/best.zip@<ablation>
(results in outputs/evaluation/Narrow1@<ablation>, paired with the full policy and the baseline on the same
test episodes).

  outputs   nopos  noaxial  nolat  onlylat  noyaw  notime  nostiff      action dimensions set to zero
            (x = along the receptacle axis, y/z = sideways, yaw, timing of the plan, servo stiffness)
  phases    only_pre (before ALIGN)  only_ins (ALIGN, INSERT, HOLD)  skip_<phase> (one phase without residual)
  size      scale050  scale075  scale125  scale150                   whole residual multiplied, then clipped
  noise     noise_train (the exploration noise of training: 0.2, x0.25 in ALIGN/INSERT/HOLD)
            noise005  noise020                                      gaussian noise on every action dimension
  inputs    blind_inrec (estimated plug tip in the receptacle frame, also in the history)
            blind_wrench (wrist force/torque, also in the history)  blind_hist (the 5 past decisions)
            blind_track (tracking error and integral)  blind_rel (plug and receptacle relative to the gripper)
            blind_arm (joint angles, speeds, gravity direction)  blind_prev (previous action)
            -> set to zero (an input the policy cannot use any more; zero = "no error / no force")
"""
import numpy as np

ACTION_DIMS = {"x": 0, "y": 1, "z": 2, "yaw": 3, "time": 4, "stiff": 5}
OUTPUTS = {"nopos": ["x", "y", "z"], "noaxial": ["x"], "nolat": ["y", "z"], "noyaw": ["yaw"],
           "notime": ["time"], "nostiff": ["stiff"], "onlylat": ["x", "yaw", "time", "stiff"]}
SCALES = {"scale050": 0.5, "scale075": 0.75, "scale125": 1.25, "scale150": 1.5}
NOISES = {"noise005": 0.05, "noise020": 0.2}
PRE = ("PREGRASP", "DESCEND", "CLOSE", "LIFT", "TRANSFER")
INS = ("ALIGN", "INSERT", "HOLD")
BLIND = ("inrec", "wrench", "hist", "track", "rel", "arm", "prev")


def all_ablations():
    return (list(OUTPUTS) + ["only_pre", "only_ins"] + [f"skip_{p.lower()}" for p in PRE + INS]
            + list(SCALES) + ["noise_train"] + list(NOISES) + [f"blind_{b}" for b in BLIND])


class Ablated:
    def __init__(self, policy, spec, seed=0, hist_k=5):
        from sim.controller import PHASES
        from sim.env import OBS_IN_REC
        if spec not in all_ablations():
            raise ValueError(f"unknown ablation {spec!r}; known: {', '.join(all_ablations())}")
        self.pol, self.spec, self.phases, self.i0, self.hist_k = policy, spec, PHASES, OBS_IN_REC, hist_k
        self.rng = np.random.default_rng(seed)

    # ---- observation blocks (actor part; the privileged critic inputs come after and are not used)
    def _blocks(self, n_actor):
        P, i0, k = len(self.phases), self.i0, self.hist_k
        base = n_actor - 12 * k                                  # without the history
        nq = (base - (i0 + 12) - 12) // 2                        # gripper 1, qn, qd, gravity 3, ages 2, prev 6
        hist = [(base + 12 * j, base + 12 * j + 12) for j in range(k)]
        return {
            "track": [(P, P + 12)],                                       # tracking error 6 + integral 6
            "rel": [(P + 12, P + 24)],                                    # plug and receptacle relative to gripper
            "inrec": [(i0, i0 + 6)] + [(a, a + 6) for a, _ in hist],      # estimated tip in receptacle (+ history)
            "wrench": [(i0 + 6, i0 + 12)] + [(a + 6, b) for a, b in hist],
            "arm": [(i0 + 13, i0 + 13 + 2 * nq + 3)],                     # joint angles, speeds, gravity direction
            "prev": [(base - 6, base)],
            "hist": hist,
        }

    def predict(self, obs, deterministic=True):
        obs = np.array(obs, dtype=np.float32, copy=True)
        phase = self.phases[int(np.argmax(obs[:len(self.phases)]))]
        if self.spec.startswith("blind_"):
            n_actor = len(obs)
            from sim.env import PRIV_DIM
            exp = len(self.phases) + 24 + 12 + 26 + 12 * self.hist_k  # actor inputs of this architecture
            if n_actor == exp + PRIV_DIM:
                n_actor = exp
            for a, b in self._blocks(n_actor)[self.spec[6:]]:
                obs[a:b] = 0.0
        act, state = self.pol.predict(obs, deterministic=True)
        act = np.array(act, dtype=np.float32, copy=True)
        s = self.spec
        if s in OUTPUTS:
            for d in OUTPUTS[s]:
                if ACTION_DIMS[d] < len(act):
                    act[ACTION_DIMS[d]] = 0.0
        elif s == "only_pre" and phase not in PRE:
            act[:] = 0.0
        elif s == "only_ins" and phase not in INS:
            act[:] = 0.0
        elif s.startswith("skip_") and phase == s[5:].upper():
            act[:] = 0.0
        elif s in SCALES:
            act *= SCALES[s]
        elif s == "noise_train":
            act += self.rng.normal(0.0, 0.2 * (0.25 if phase in INS else 1.0), size=act.shape)
        elif s in NOISES:
            act += self.rng.normal(0.0, NOISES[s], size=act.shape)
        return np.clip(act, -1.0, 1.0), state
