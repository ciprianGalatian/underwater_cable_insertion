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

"""Closed-loop stability monitor: is the controller (classical or classical + residual RL) stable, marginally stable
or unstable under the active disturbances?"""
from __future__ import annotations

import math

import numpy as np

DEFAULTS = {
    "window": 1.0,                 # [s] envelope window
    "hp_window": 0.5,              # [s] moving-average window of the high-pass filter
    "growth_windows": 4,           # windows used for the growth-rate fit (end of the episode)
    "osc_marginal_mm": 1.0,        # [mm] TCP oscillation RMS that counts as a sustained oscillation
    "osc_unstable_mm": 5.0,        # [mm] ... and as a large one (with growth)
    "growth_unstable": 0.25,       # [1/s] envelope growth rate -> unstable (doubling in < 2.8 s)
    "decay_min": 0.10,             # [1/s] an oscillation must decay at least this fast to be "damped"
    "qd_osc_marginal": 0.05,       # [rad/s] joint-velocity oscillation RMS (null-space / joint chatter)
    "torque_sat_marginal": 0.05,   # fraction of time any arm joint is torque-saturated
    "thrust_sat_marginal": 0.10,   # fraction of time any thruster axis is saturated
    "force_chatter_marginal_N": 5.0,  # [N] oscillation RMS of the socket force
    "vehicle_osc_marginal_mm": 10.0,  # [mm] vehicle oscillation RMS about its set-point (above the wave band)
    "divergence": {                # online limits: the episode ends as failure "unstable:<what>"
        "track_err_m": 0.10, "track_err_time": 0.5,
        "vehicle_excursion_m": 0.5, "vehicle_tilt_deg": 30.0,
        "joint_speed_rad_s": 6.0,
    },
}


def _merge(a: dict, b: dict | None) -> dict:
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _highpass(x: np.ndarray, n: int) -> np.ndarray:
    """x - centred moving average (edges use the available samples)."""
    if x.ndim == 1:
        x = x[:, None]
    n = min(n, len(x))
    if len(x) < 3 or n < 2:
        return np.zeros_like(x)
    k = np.ones(n) / n
    ones = np.convolve(np.ones(len(x)), k, mode="same")
    ma = np.stack([np.convolve(x[:, j], k, mode="same") / ones for j in range(x.shape[1])], axis=1)
    return x - ma


def _highpass_seg(x: np.ndarray, n: int, seg: np.ndarray) -> np.ndarray:
    """High-pass each segment separately (pre-roll / task): no artificial transient at the switch."""
    if x.ndim == 1:
        x = x[:, None]
    out = np.zeros_like(x, dtype=float)
    for s_ in np.unique(seg):
        idx = np.nonzero(seg == s_)[0]
        out[idx] = _highpass(x[idx], n)
    return out


def _envelope(hp: np.ndarray, n: int) -> np.ndarray:
    """RMS of the vector oscillation in consecutive windows of n samples."""
    m = len(hp) // n
    if m == 0:
        return np.zeros(0)
    e2 = np.sum(hp[: m * n] ** 2, axis=1).reshape(m, n)
    return np.sqrt(np.mean(e2, axis=1))


def _growth(env: np.ndarray, win: float, k: int, floor: float) -> float:
    """Slope of log(envelope) over the last k windows [1/s]; 0 if the oscillation is below `floor`."""
    e = env[-k:]
    if len(e) < 3 or np.max(e) < floor:
        return 0.0
    t = np.arange(len(e)) * win
    return float(np.polyfit(t, np.log(np.maximum(e, floor * 1e-2)), 1)[0])


class StabilityMonitor:
    def __init__(self, env, cfg: dict | None = None):
        self.env = env
        self.cfg = _merge(DEFAULTS, cfg)
        p = env.physics
        self.tau_lim = np.abs(p.model.actuator_forcerange[p.arm_aids, 1]).copy()
        self.tau_lim[self.tau_lim <= 0] = np.inf
        self.reset()

    def reset(self):
        self.t, self.phase = [], []
        self.e, self.qd, self.vpos, self.vatt, self.force = [], [], [], [], []
        self.tau_sat, self.thr_sat = [], []
        self.over_track = 0.0
        self.diverged = None           # reason string once a divergence limit / NaN was hit
        self._summary = None

    # online
    def record(self, out, target: np.ndarray | None = None, t: float | None = None,
               socket_force: float | None = None) -> str | None:
        """Call once per control step after the physics step (also during the disturbance pre-roll, with the held pose
        as `target` and t < 0)."""
        env, p = self.env, self.env.physics
        d = p.data
        pos, _ = env.kin.fk(p.arm_q())
        tgt = target
        if tgt is None:     # the commanded pose (baseline target + residual offset), else the baseline target
            tgt = getattr(env.controller, "track_target", None)
        if tgt is None:
            tgt = env.controller.last_target
        e = (tgt[:3, 3] - pos) if tgt is not None else np.zeros(3)
        qd = p.arm_qd()
        tau = np.abs(d.actuator_force[p.arm_aids])
        bp, bR = p.base_pose()
        sp = d.mocap_pos[p.base_mid]
        R_sp = _quat_mat(d.mocap_quat[p.base_mid])
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R_sp.T @ bR) - 1) / 2))))
        bc = env.dist.plugins["base_coupling"]
        thr = 0.0
        if bc.active:
            Rb = bR
            f = Rb.T @ bc.thrust[:3]
            tq = Rb.T @ bc.thrust[3:]
            thr = float(np.any(np.abs(f) >= 0.98 * bc.fmax) or np.any(np.abs(tq) >= 0.98 * bc.tmax))
        self.t.append(env.t if t is None else t)
        self.phase.append(out.phase if out is not None else "PREROLL")
        self.e.append(e)
        self.qd.append(qd)
        self.vpos.append(bp - sp)
        self.vatt.append(tilt)
        if socket_force is None:
            socket_force = float(env.gt.get("socket_force", 0.0)) if hasattr(env, "gt") else 0.0
        self.force.append(socket_force)
        self.tau_sat.append(float(np.any(tau >= 0.98 * self.tau_lim)))
        self.thr_sat.append(thr)
        # divergence limits
        dv = self.cfg["divergence"]
        if np.linalg.norm(e) > dv["track_err_m"]:
            self.over_track += env.dt
        else:
            self.over_track = 0.0
        reason = None
        if self.over_track >= dv["track_err_time"]:
            reason = "tracking_lost"
        elif np.linalg.norm(bp - sp) > dv["vehicle_excursion_m"]:
            reason = "vehicle_excursion"
        elif tilt > dv["vehicle_tilt_deg"]:
            reason = "vehicle_tilt"
        elif np.max(np.abs(qd)) > dv["joint_speed_rad_s"]:
            reason = "joint_speed"
        if reason and self.diverged is None:
            self.diverged = reason
        return reason

    def mark_numerical_divergence(self):
        if self.diverged is None:
            self.diverged = "sim_diverged"

    # episode summary
    def summary(self) -> dict:
        if self._summary is not None and len(self.t) == self._summary["_n"]:
            return self._summary
        c = self.cfg
        dt = self.env.dt
        n = len(self.t)
        nw = max(2, int(round(c["window"] / dt)))
        nh = max(2, int(round(c["hp_window"] / dt)))
        out = {"_n": n}
        if n < 2:
            out.update({"class": "unstable" if self.diverged else "stable", "reasons": [self.diverged] if self.diverged else []})
            self._summary = out
            return out
        seg = (np.array(self.phase) == "PREROLL").astype(int)
        E = np.array(self.e)
        Ehp = _highpass_seg(E, nh, seg)
        env_e = _envelope(Ehp, nw)
        QDhp = _highpass_seg(np.array(self.qd), nh, seg)
        env_q = _envelope(QDhp, nw)
        V = np.array(self.vpos)
        # vehicle: high-pass with a long window so that wave-following (period > 4 s) is not counted
        Vhp = _highpass(V, max(2, int(round(2.0 / dt))))
        F = np.array(self.force)[:, None]
        Fhp = _highpass_seg(F, nh, seg)
        k = int(c["growth_windows"])
        lam = _growth(env_e, c["window"], k, floor=0.2e-3)
        osc_late = float(np.mean(env_e[-2:])) if len(env_e) else 0.0
        # dominant oscillation frequency of the TCP error over the last 4 s (compare with the disturbance
        # frequencies, e.g. vortex_shedding.max_freq_Hz: equal -> forced vibration the loop does not reject;
        # different -> a lightly damped / self-excited closed-loop mode)
        tail = Ehp[-max(8, int(round(4.0 / dt))):]
        spec = np.sum(np.abs(np.fft.rfft(tail * np.hanning(len(tail))[:, None], axis=0)) ** 2, axis=1)
        freqs = np.fft.rfftfreq(len(tail), dt)
        f_dom = float(freqs[1 + int(np.argmax(spec[1:]))]) if len(spec) > 2 else 0.0
        out.update({
            "observed_s": n * dt,
            "preroll_s": float(np.sum(seg)) * dt,
            "osc_freq_Hz": f_dom,
            "osc_rms_mm": float(np.sqrt(np.mean(np.sum(Ehp ** 2, axis=1))) * 1000),
            "osc_peak_window_mm": float(np.max(env_e) * 1000) if len(env_e) else 0.0,
            "osc_late_mm": osc_late * 1000,
            "growth_rate": lam,
            "qd_osc_rms": float(np.sqrt(np.mean(np.sum(QDhp ** 2, axis=1)))),
            "qd_osc_late": float(np.mean(env_q[-2:])) if len(env_q) else 0.0,
            "track_peak_mm": float(np.max(np.linalg.norm(E, axis=1)) * 1000),
            "track_rms_mm": float(np.sqrt(np.mean(np.sum(E ** 2, axis=1))) * 1000),
            "torque_sat_frac": float(np.mean(self.tau_sat)),
            "thrust_sat_frac": float(np.mean(self.thr_sat)),
            "vehicle_peak_mm": float(np.max(np.linalg.norm(V, axis=1)) * 1000),
            "vehicle_osc_mm": float(np.sqrt(np.mean(np.sum(Vhp ** 2, axis=1))) * 1000),
            "vehicle_tilt_peak_deg": float(np.max(self.vatt)),
            "force_chatter_N": float(np.sqrt(np.mean(Fhp ** 2))),
        })
        reasons_u, reasons_m = [], []
        if self.diverged:
            reasons_u.append(self.diverged)
        if lam > c["growth_unstable"] and osc_late * 1000 > c["osc_unstable_mm"]:
            reasons_u.append(f"growing_oscillation(lambda={lam:.2f}/s)")
        if lam > -c["decay_min"] and osc_late * 1000 > c["osc_marginal_mm"]:
            reasons_m.append("sustained_oscillation")
        if out["qd_osc_late"] > c["qd_osc_marginal"] and lam > -c["decay_min"]:
            reasons_m.append("joint_chatter")
        if out["torque_sat_frac"] > c["torque_sat_marginal"]:
            reasons_m.append("torque_saturation")
        if out["thrust_sat_frac"] > c["thrust_sat_marginal"]:
            reasons_m.append("thruster_saturation")
        # (peak tracking error is reported but not used: a re-targeting jump of the command is a task /
        #  performance issue, not a property of the feedback loop)
        if out["force_chatter_N"] > c["force_chatter_marginal_N"]:
            reasons_m.append("contact_chatter")
        if out["vehicle_osc_mm"] > c["vehicle_osc_marginal_mm"]:
            reasons_m.append("vehicle_oscillation")
        # two loops: the arm (classical controller [+ residual policy]) and the vehicle station keeping.
        # The residual policy acts on the arm only, so the two verdicts are reported separately.
        VEH = ("vehicle_excursion", "vehicle_tilt", "thruster_saturation", "vehicle_oscillation")

        def cls(ru, rm):
            return "unstable" if ru else ("marginal" if rm else "stable")
        out["class_arm"] = cls([r for r in reasons_u if r not in VEH], [r for r in reasons_m if r not in VEH])
        out["class_vehicle"] = cls([r for r in reasons_u if r in VEH or r == "sim_diverged"],
                                   [r for r in reasons_m if r in VEH])
        out["class"] = cls(reasons_u, reasons_m)
        out["reasons"] = reasons_u + reasons_m
        self._summary = out
        return out

    def info(self) -> dict:
        s = self.summary()
        return {k: v for k, v in s.items() if not k.startswith("_")}

    def series(self) -> dict:
        """Raw time series (for plots)."""
        return {"t": np.array(self.t), "phase": np.array(self.phase), "track_err": np.array(self.e),
                "qd": np.array(self.qd), "vehicle_err": np.array(self.vpos), "vehicle_tilt_deg": np.array(self.vatt),
                "socket_force": np.array(self.force), "torque_sat": np.array(self.tau_sat),
                "thrust_sat": np.array(self.thr_sat)}


def _quat_mat(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
