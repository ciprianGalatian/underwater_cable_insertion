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

"""Classical (hand-engineered) pick-and-insert controller, expressed entirely in the ROBOT BASE frame."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .geometry import clip_norm, exp_so3, inv_T, log_so3, make_T, minimum_jerk, minimum_jerk_rate

PHASES = ("PREGRASP", "DESCEND", "CLOSE", "LIFT", "TRANSFER", "ALIGN", "INSERT", "HOLD", "RELEASE",
          "RETREAT", "DONE", "ABORT")
MOTION_PHASES = ("PREGRASP", "DESCEND", "LIFT", "TRANSFER", "ALIGN", "INSERT", "RETREAT")

# TCP orientation relative to the connector frame for a top-down grasp:
# tool z = -connector z (approach from above), tool x = -connector x (nose points along -tool x),
# tool y = connector y (fingers close across the connector width).
R_CONN_TCP = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])

DEFAULTS = {
    "style": "palomeras2016",     # palomeras2016 | enhanced
    "kp_pos": 2.0,                # 1/s   resolved-rate P gain (palomeras2016)
    "kp_rot": 2.0,                # 1/s
    "waypoint_tol_fine": 0.002,   # m     grasp / pre-plug / plug waypoints (paper: ~2 mm waypoint precision)
    "waypoint_tol_free": 0.010,   # m     free-space waypoints (pre-grasp, lift, transfer)
    "waypoint_tol_rot_deg": 1.0,
    "waypoint_timeout": 3.0,
    "plug_tol": 0.0005,           # m     the plug waypoint (full depth) counts as reached within this      # s     after the nominal travel time: give up converging and move on
    "via_tol_pos": 0.005,         # m     pass-through waypoints
    "spring_stiffness": 1500.0,   # N/m   equivalent of the compliant connector handle (palomeras2016)
    "spring_travel_lat": 0.006,   # m
    "spring_travel_axial": 0.02,  # m     (K * travel = 30 N)
    "pregrasp_height": 0.10,      # m above the grasp pose
    "lift_height": 0.07,          # m lift after closing
    "transfer_clearance": 0.06,   # m: travel this much above the higher of lift / pre-insert height
    "standoff": 0.045,            # m: connector tip distance in front of the funnel mouth before insertion
    "max_speed": 0.15,            # m/s average Cartesian speed for free-space segments
    "max_rot_speed": 0.8,         # rad/s
    "descend_speed": 0.05,        # m/s
    "insert_speed": 0.012,        # m/s inside the funnel/channel
    "approach_speed": 0.04,       # m/s until the tip is 5 mm before the funnel mouth
    "insert_depth_margin": 0.003, # m: aim this far short of the back stop
    "close_time": 1.0,            # s (finger ramp ~0.5 s + force build-up)
    "hold_time": 0.6,             # s
    "release": False,             # open the gripper and retreat after seating
    "ki_pos": 3.0,                # 1/s Cartesian integral gain
    "ki_rot": 3.0,
    "integral_limit_pos": 0.02,   # m
    "integral_limit_rot": 0.05,   # rad
    "admittance_stiffness": 1500.0,  # N/m lateral compliance during insertion
    "admittance_limit": 0.006,    # m
    "receptacle_tracking": 0.3,   # smoothing factor for continuous receptacle re-estimation (ALIGN/INSERT)
    "insert_force_stop": 30.0,    # N axial force: stop pushing
    "abort_force": 150.0,         # N wrist force
    "align_tol_pos": 0.0008,      # m
    "align_tol_rot_deg": 0.8,
    "align_timeout": 3.0,
    "max_estimate_age": 0.3,      # s: never start inserting with an older receptacle estimate
    "filter_alpha": 0.5,          # smoothing of new camera estimates (oracle_3d: exact, unaffected)
    "gate_pos": 0.03,             # m: reject a detection that jumps more than this ...
    "gate_rot_deg": 15.0,         # ... or rotates more than this (unless it persists)
    "inhand_gate_pos": 0.005,     # m: after the grasp, ignore in-hand estimates that jump more than this ...
    "inhand_gate_rot_deg": 5.0,   # ... or rotate more than this
    "ik_iters": 4,
    "max_joint_speed": 1.2,       # rad/s
    "grasp_width_tol": 0.004,     # m: opening must be within width +- tol after closing
    "tracking_abort": 0.05,       # m TCP error -> abort
}


@dataclass
class ControlInput:
    t: float
    q: np.ndarray
    qd: np.ndarray
    gripper_opening: float
    wrench: np.ndarray                       # (6,) wrist F/T in the sensor frame
    gravity_base: np.ndarray                 # gravity vector in the base frame (IMU)
    T_base_connector: np.ndarray | None      # latest estimate (None if never seen)
    T_base_receptacle: np.ndarray | None
    connector_age: float = math.inf          # s since that estimate's image was taken
    receptacle_age: float = math.inf
    T_base_tcp_at_connector_image: np.ndarray | None = None  # FK at the connector image's capture time
    receptacle_predicted: bool = False       # receptacle hidden: last estimate carried with the vehicle odometry
    t_real: float | None = None              # real time when the controller runs on a slowed / paused clock


@dataclass
class ControlOutput:
    q_cmd: np.ndarray
    tau_ff: np.ndarray
    qd_ff: np.ndarray
    close_gripper: bool
    phase: str
    info: dict = field(default_factory=dict)


class PoseFilter:
    """Exponential smoothing of pose estimates with outlier gating (only new images update it)."""

    def __init__(self, alpha: float, gate_pos: float, gate_rot: float, max_outliers: int = 4):
        self.alpha, self.gate_pos, self.gate_rot, self.max_out = alpha, gate_pos, gate_rot, max_outliers
        self.T: np.ndarray | None = None
        self.stamp = None
        self.outliers = 0

    def update(self, T_new: np.ndarray | None, stamp: float) -> np.ndarray | None:
        if T_new is None or stamp == self.stamp:
            return self.T
        self.stamp = stamp
        if self.T is None:
            self.T = T_new.copy()
            return self.T
        dp = float(np.linalg.norm(T_new[:3, 3] - self.T[:3, 3]))
        dr = float(np.linalg.norm(log_so3(T_new[:3, :3] @ self.T[:3, :3].T)))
        if dp > self.gate_pos or dr > self.gate_rot:
            self.outliers += 1
            if self.outliers <= self.max_out:
                return self.T          # reject a single bad detection
        self.outliers = 0
        T = self.T.copy()
        T[:3, 3] += self.alpha * (T_new[:3, 3] - T[:3, 3])
        T[:3, :3] = exp_so3(self.alpha * log_so3(T_new[:3, :3] @ T[:3, :3].T)) @ T[:3, :3]
        self.T = T
        return T


class MinJerkSegment:
    def __init__(self, t0: float, T_a: np.ndarray, T_b: np.ndarray, duration: float):
        self.t0, self.Ta, self.Tb, self.T = t0, T_a.copy(), T_b.copy(), max(duration, 1e-3)
        self.dp = T_b[:3, 3] - T_a[:3, 3]
        self.w = log_so3(T_b[:3, :3] @ T_a[:3, :3].T)

    def sample(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        s = (t - self.t0) / self.T
        a, da = minimum_jerk(s), minimum_jerk_rate(s) / self.T
        if s >= 1.0:
            da = 0.0
        pose = np.eye(4)
        pose[:3, 3] = self.Ta[:3, 3] + a * self.dp
        pose[:3, :3] = exp_so3(a * self.w) @ self.Ta[:3, :3]
        return pose, np.concatenate([da * self.dp, da * self.w])

    def done(self, t: float) -> bool:
        return t >= self.t0 + self.T

    def retarget(self, T_b: np.ndarray):
        """Move the end point (visual servoing on a drifting target); the path stays smooth."""
        self.Tb = T_b.copy()
        self.dp = T_b[:3, 3] - self.Ta[:3, 3]
        self.w = log_so3(T_b[:3, :3] @ self.Ta[:3, :3].T)


class WaypointFollower:
    """Resolved-rate Cartesian P-control towards a list of waypoints (Palomeras et al."""

    def __init__(self, t, start, waypoints, v_max, w_max, kp, kr, tol, tol_rot, via_tol, timeout=math.inf):
        self.timeout = timeout
        self.ref = start.copy()
        pts = [start[:3, 3]] + [w[:3, 3] for w in waypoints]
        self.t_give_up = t + sum(float(np.linalg.norm(b - a)) for a, b in zip(pts, pts[1:])) / max(v_max, 1e-6) + timeout
        self.wps = [w.copy() for w in waypoints]
        self.idx = 0
        self.t_last = t
        self.v_max, self.w_max, self.kp, self.kr = v_max, w_max, kp, kr
        self.tol, self.tol_rot, self.via_tol = tol, tol_rot, via_tol
        self.twist = np.zeros(6)

    def _err(self):
        wp = self.wps[self.idx]
        return wp[:3, 3] - self.ref[:3, 3], log_so3(wp[:3, :3] @ self.ref[:3, :3].T)

    def _advance(self, t):
        dt = t - self.t_last
        if dt <= 0:
            return
        self.t_last = t
        ep, er = self._err()
        while self.idx < len(self.wps) - 1 and np.linalg.norm(ep) < self.via_tol:
            self.idx += 1
            ep, er = self._err()
        v = clip_norm(self.kp * ep, self.v_max)
        w = clip_norm(self.kr * er, self.w_max)
        # never overshoot the waypoint within one step
        if np.linalg.norm(v) * dt > np.linalg.norm(ep):
            v = ep / dt
        if np.linalg.norm(w) * dt > np.linalg.norm(er):
            w = er / dt
        self.ref[:3, 3] += v * dt
        self.ref[:3, :3] = exp_so3(w * dt) @ self.ref[:3, :3]
        self.twist = np.concatenate([v, w])

    def sample(self, t):
        self._advance(t)
        return self.ref.copy(), self.twist.copy()

    def done(self, t):
        self._advance(t)
        ep, er = self._err()
        last = self.idx == len(self.wps) - 1
        return last and ((np.linalg.norm(ep) < self.tol and np.linalg.norm(er) < self.tol_rot) or t >= self.t_give_up)

    def retarget(self, T_b):
        self.wps[-1] = T_b.copy()

    def set_target(self, T_b, v_max=None, tol=None, t=None):
        """New single target. A target that moves (visual servoing) keeps its clock; a new one restarts it."""
        new = float(np.linalg.norm(T_b[:3, 3] - self.wps[-1][:3, 3])) > 0.02 or len(self.wps) > 1
        self.wps, self.idx = [T_b.copy()], 0
        if v_max is not None:
            self.v_max = v_max
        if t is not None and (new or getattr(self, "_phase_key", None) != getattr(self, "_new_key", None)):
            self.t_give_up = t + float(np.linalg.norm(T_b[:3, 3] - self.ref[:3, 3])) / max(self.v_max, 1e-6) + self.timeout
            self._phase_key = getattr(self, "_new_key", None)
        if tol is not None:
            self.tol = tol


class ClassicalController:
    def __init__(self, kinematics, meta: dict, params: dict | None = None, nominal_net_mass=None):
        self.kin = kinematics
        self.meta = meta
        self.cfg = {**DEFAULTS, **(params or {})}
        conn = meta["connector"]
        self.tip_x = float(conn["tip_x"])
        self.conn_width = float(conn["width"])
        self.rec_depth = float(meta["receptacle"]["depth"])
        self.funnel_depth = float(meta["receptacle"]["funnel_depth"])
        self.net_mass = nominal_net_mass      # weight - buoyancy per body, controller's nominal model
        self.T_conn_tcp = make_T(R_CONN_TCP, np.zeros(3))
        self.R_pref = None          # preferred tool orientation (set from the first measured TCP pose)
        self.grasp_latched = False
        if self.cfg["style"] not in ("palomeras2016", "enhanced"):
            raise ValueError(f"unknown controller.style {self.cfg['style']!r} (palomeras2016 | enhanced)")
        self.paper = self.cfg["style"] == "palomeras2016"
        self.reset_state()

    # helpers
    def reset_state(self):
        self.phase = "PREGRASP"
        self.phase_t0 = 0.0
        self.segments: list[MinJerkSegment] = []
        self.q_cmd: np.ndarray | None = None
        self.q_posture: np.ndarray | None = None
        self.integral = np.zeros(6)
        self.T_tcp_conn: np.ndarray | None = None   # in-hand connector pose (estimated at grasp)
        self.T_rec: np.ndarray | None = None        # receptacle estimate latched for the insertion
        self.wrench_tare = np.zeros(6)
        self.insert_s = 0.0
        self.adm_offset = np.zeros(2)
        self.spring_offset = np.zeros(3)
        self.good_count = 0
        self.align_converged: bool | None = None    # None: ALIGN never finished
        self.align_time: float | None = None
        self.abort_reason: str | None = None
        self.track_bad_t = 0.0
        self.last_target = None
        self.track_target = None
        self.events: list[str] = []
        self.grip_closed = False
        self.f_conn = PoseFilter(self.cfg["filter_alpha"], self.cfg["gate_pos"], math.radians(self.cfg["gate_rot_deg"]))
        self.f_rec = PoseFilter(self.cfg["filter_alpha"], self.cfg["gate_pos"], math.radians(self.cfg["gate_rot_deg"]))

    def _goto(self, phase: str, t: float):
        if phase == "CLOSE":
            self.grip_closed = True
        elif phase == "RELEASE":
            self.grip_closed = False
        self.phase, self.phase_t0 = phase, t
        self.good_count = 0
        self.events.append(f"{t:6.2f}s -> {phase}")

    def _abort(self, reason: str, t: float):
        if self.phase not in ("ABORT", "DONE"):
            self.abort_reason = reason
            self._goto("ABORT", t)

    def _duration(self, Ta, Tb, v=None, w=None, min_t=0.8) -> float:
        v = v or self.cfg["max_speed"]
        w = w or self.cfg["max_rot_speed"]
        dist = float(np.linalg.norm(Tb[:3, 3] - Ta[:3, 3]))
        ang = float(np.linalg.norm(log_so3(Tb[:3, :3] @ Ta[:3, :3].T)))
        return max(min_t, dist / v, ang / w)

    def _follower(self, t, start, waypoints, speed=None, fine=False):
        c = self.cfg
        tol = c["waypoint_tol_fine"] if fine else c["waypoint_tol_free"]
        return WaypointFollower(t, start, waypoints, speed or c["max_speed"], c["max_rot_speed"], c["kp_pos"],
                                c["kp_rot"], tol, math.radians(c["waypoint_tol_rot_deg"]),
                                max(c["via_tol_pos"], tol), c["waypoint_timeout"])

    def _hold(self, t: float, target: np.ndarray, speed=None, tol=None):
        """Command a (moving) set-point: min-jerk style jumps to it, the P-control follower converges to it."""
        if not self.paper:
            self.segments = [MinJerkSegment(t, target, target, 1e-3)]
        elif self.segments and isinstance(self.segments[-1], WaypointFollower):
            f = self.segments[-1]
            f._new_key = (self.phase, self.phase_t0)          # restart the give-up clock once per phase
            f.set_target(target, speed, tol=tol or self.cfg["waypoint_tol_fine"], t=t)
        else:
            start = self.last_target if self.last_target is not None else target
            self.segments = [self._follower(t, start, [target], speed, fine=True)]
            if tol is not None:
                self.segments[-1].tol = tol

    def _plan(self, t: float, waypoints: list[np.ndarray], start: np.ndarray, speed=None, fine=False):
        if self.paper:
            self.segments = [self._follower(t, start, waypoints, speed, fine)]
            return
        self.segments = []
        t0, cur = t, start
        for wp in waypoints:
            d = self._duration(cur, wp, v=speed)
            self.segments.append(MinJerkSegment(t0, cur, wp, d))
            t0 += d
            cur = wp

    def _traj(self, t: float):
        for seg in self.segments:
            if not seg.done(t):
                return seg.sample(t)
        return self.segments[-1].sample(t)

    def _traj_done(self, t: float) -> bool:
        return not self.segments or self.segments[-1].done(t)

    def up(self, g_base: np.ndarray) -> np.ndarray:
        return -g_base / max(np.linalg.norm(g_base), 1e-9)

    def grasp_tcp_pose(self, T_base_conn: np.ndarray) -> np.ndarray:
        """Top-down grasp."""
        if not self.grasp_latched and self.R_pref is not None:
            # the jaws can close on the connector from two sides (180 deg apart): take the one the arm can
            # reach from where it is, with the least wrist motion; the orientation closest to the current
            # tool orientation only breaks ties (it alone can pick a pose behind a joint limit)
            flip = make_T(np.diag([-1.0, -1.0, 1.0]), np.zeros(3))
            cands = [self.T_conn_tcp, self.T_conn_tcp @ flip]
            ang = [float(np.linalg.norm(log_so3((T_base_conn @ c)[:3, :3] @ self.R_pref.T))) for c in cands]
            score = list(ang)
            q0 = self.q_cmd if self.q_cmd is not None else None
            sols = [None, None]
            if q0 is not None:
                for i, c in enumerate(cands):
                    pre = T_base_conn @ c
                    pre[:3, 3] += np.array([0.0, 0.0, self.cfg["pregrasp_height"]])
                    q, ok, _, _ = self.kin.ik(pre[:3, 3], pre[:3, :3], q0, posture=q0, iters=200)
                    lim = float(np.min(np.minimum(q - self.kin.lo, self.kin.hi - q)))
                    feasible = ok and lim > 0.05 and self.kin.manipulability(q) > 0.05
                    score[i] = (0 if feasible else 10) + float(np.linalg.norm(q - q0)) + 0.1 * ang[i]
                    sols[i] = q
            best = int(np.argmin(score))
            self.T_conn_tcp = cands[best]
            if sols[best] is not None:
                # resolve the arm's redundancy (7 joints, 6-D task) towards that reachable configuration,
                # so the Cartesian path does not drift into an elbow limit or a wrist singularity
                self.q_posture = sols[best].copy()
            self.grasp_latched = True
        return T_base_conn @ self.T_conn_tcp

    def preinsert_tcp_pose(self, T_base_rec: np.ndarray, extra_x: float = 0.0) -> np.ndarray:
        """TCP pose that puts the connector tip `standoff` in front of the funnel mouth, axis aligned."""
        x_tip = -self.funnel_depth - self.cfg["standoff"] + extra_x
        T_conn = T_base_rec @ make_T(np.eye(3), [x_tip - self.tip_x, 0.0, 0.0])
        return T_conn @ inv_T(self.T_tcp_conn)

    def _track_receptacle(self, inp: "ControlInput"):
        """Visual servoing: blend the latched receptacle pose towards each fresh estimate (the UUV drifts)."""
        if inp.T_base_receptacle is None or inp.receptacle_age > 0.3 or self.T_rec is None:
            return
        a = self.cfg["receptacle_tracking"]
        new = inp.T_base_receptacle
        T = self.T_rec.copy()
        T[:3, 3] += a * (new[:3, 3] - T[:3, 3])
        T[:3, :3] = exp_so3(a * log_so3(new[:3, :3] @ T[:3, :3].T)) @ T[:3, :3]
        self.T_rec = T

    def _track_in_hand(self, inp: "ControlInput", T_now: np.ndarray):
        """Re-estimate the connector pose in the hand from fresh camera estimates (it can twist between the pads under
        cable pull / contact)."""
        if inp.T_base_connector is None or inp.connector_age > 0.3 or self.T_tcp_conn is None:
            return
        a = self.cfg["receptacle_tracking"]
        ref = inp.T_base_tcp_at_connector_image if inp.T_base_tcp_at_connector_image is not None else T_now
        new = inv_T(ref) @ inp.T_base_connector
        # plausibility gate: the connector cannot jump in the hand (a slip that large ends the grasp anyway)
        if (np.linalg.norm(new[:3, 3] - self.T_tcp_conn[:3, 3]) > self.cfg["inhand_gate_pos"] or
                np.linalg.norm(log_so3(new[:3, :3] @ self.T_tcp_conn[:3, :3].T)) > math.radians(self.cfg["inhand_gate_rot_deg"])):
            return
        T = self.T_tcp_conn.copy()
        T[:3, 3] += a * (new[:3, 3] - T[:3, 3])
        T[:3, :3] = exp_so3(a * log_so3(new[:3, :3] @ T[:3, :3].T)) @ T[:3, :3]
        self.T_tcp_conn = T

    def connector_in_receptacle(self, T_base_tcp: np.ndarray) -> np.ndarray:
        """Estimated connector pose in the (latched) receptacle frame, from FK + in-hand estimate."""
        return inv_T(self.T_rec) @ T_base_tcp @ self.T_tcp_conn

    # main step
    def act(self, inp: ControlInput, dt: float, residual_offset: np.ndarray | None = None) -> ControlOutput:
        c = self.cfg
        t = inp.t
        # filtered, outlier-gated estimates (exact estimates pass through unchanged)
        ts = inp.t_real if inp.t_real is not None else t       # image time stamps are in real time
        if self.T_tcp_conn is None:
            inp.T_base_connector = self.f_conn.update(inp.T_base_connector, ts - inp.connector_age)
        inp.T_base_receptacle = self.f_rec.update(inp.T_base_receptacle, ts - inp.receptacle_age)
        p_now, r_now = self.kin.fk(inp.q)
        T_now = make_T(r_now, p_now)
        up = self.up(inp.gravity_base)
        if self.R_pref is None:
            self.R_pref = r_now.copy()
        if self.q_cmd is None:
            self.q_cmd = inp.q.copy()
            self.q_posture = inp.q.copy()
            self.last_target = T_now.copy()
        force = float(np.linalg.norm(inp.wrench[:3] - self.wrench_tare[:3]))

        if self.phase in ("LIFT", "TRANSFER", "ALIGN", "INSERT", "HOLD"):
            self._track_in_hand(inp, T_now)

        # state machine
        if self.phase == "PREGRASP":
            if inp.T_base_connector is None or inp.T_base_receptacle is None:
                target = self.last_target  # wait for perception
                self.segments = []
            else:
                if not self.segments:
                    grasp = self.grasp_tcp_pose(inp.T_base_connector)
                    pre = grasp.copy()
                    pre[:3, 3] += up * c["pregrasp_height"]
                    self._plan(t, [pre], T_now)
                elif inp.connector_age < 0.3:
                    pre = self.grasp_tcp_pose(inp.T_base_connector)
                    pre[:3, 3] += up * c["pregrasp_height"]
                    self.segments[-1].retarget(pre)
                if self._traj_done(t):
                    grasp = self.grasp_tcp_pose(inp.T_base_connector)  # refreshed estimate
                    self._goto("DESCEND", t)
                    self._plan(t, [grasp], self._traj(t)[0], speed=c["descend_speed"], fine=True)
        elif self.phase == "DESCEND":
            if inp.T_base_connector is not None and inp.connector_age < 0.3:
                self.segments[-1].retarget(self.grasp_tcp_pose(inp.T_base_connector))
            gave_up = self.paper and isinstance(self.segments[-1], WaypointFollower) and t >= self.segments[-1].t_give_up
            if self._traj_done(t) and (np.linalg.norm(p_now - self._traj(t)[0][:3, 3]) < 0.002 or gave_up):
                self._goto("CLOSE", t)
        elif self.phase == "CLOSE":
            if t - self.phase_t0 >= c["close_time"]:
                w = inp.gripper_opening
                if abs(w - self.conn_width) > c["grasp_width_tol"]:
                    self._abort("grasp_missed" if w < self.conn_width else "grasp_blocked", t)
                else:
                    # in-hand pose: fresh camera estimate if available, else the nominal grasp
                    if inp.T_base_connector is not None and inp.connector_age < 0.25:
                        ref = inp.T_base_tcp_at_connector_image
                        self.T_tcp_conn = inv_T(ref if ref is not None else T_now) @ inp.T_base_connector
                    else:
                        self.T_tcp_conn = inv_T(self.T_conn_tcp)
                    lift = self._traj(t)[0].copy()
                    lift[:3, 3] += up * c["lift_height"]
                    self._goto("LIFT", t)
                    self._plan(t, [lift], self._traj(t)[0], speed=c["descend_speed"] * 1.5)
        elif self.phase == "LIFT":
            if self._traj_done(t):
                if inp.T_base_receptacle is None:
                    self._abort("receptacle_not_visible", t)
                else:
                    self.T_rec = inp.T_base_receptacle.copy()
                    pre = self.preinsert_tcp_pose(self.T_rec)
                    cur = self._traj(t)[0]
                    h = max(float(cur[:3, 3] @ up), float(pre[:3, 3] @ up)) + c["transfer_clearance"]
                    via1 = cur.copy()
                    via1[:3, 3] += up * (h - float(cur[:3, 3] @ up))
                    via2 = pre.copy()
                    via2[:3, 3] += up * (h - float(pre[:3, 3] @ up))
                    self._goto("TRANSFER", t)
                    self._plan(t, [via1, via2, pre], cur)
        elif self.phase == "TRANSFER":
            self._track_receptacle(inp)
            self.segments[-1].retarget(self.preinsert_tcp_pose(self.T_rec))
            if self._traj_done(t):
                self._goto("ALIGN", t)
        elif self.phase == "ALIGN":
            self._track_receptacle(inp)
            target = self.preinsert_tcp_pose(self.T_rec)
            self._hold(t, target, speed=c["approach_speed"])
            rel = self.connector_in_receptacle(T_now)
            want = make_T(np.eye(3), [-self.funnel_depth - c["standoff"] - self.tip_x, 0, 0])
            e_lat = float(np.linalg.norm(rel[1:3, 3] - want[1:3, 3]))
            e_ang = math.degrees(float(np.linalg.norm(log_so3(rel[:3, :3]))))
            fresh = inp.receptacle_age <= c["max_estimate_age"]
            if self.paper:
                # Palomeras et al.: the plug starts once the pre-plug waypoint is reached (no fine alignment)
                ok = fresh and self._traj_done(t) and float(np.linalg.norm(self._traj(t)[0][:3, 3] - p_now)) < 0.002
            else:
                ok = fresh and e_lat < c["align_tol_pos"] and e_ang < c["align_tol_rot_deg"]
            if not fresh and t - self.phase_t0 > c["align_timeout"]:
                self._abort("receptacle_not_visible", t)
            self.good_count = self.good_count + 1 if ok else 0
            if self.good_count >= 8 or (fresh and t - self.phase_t0 > c["align_timeout"]):
                self.align_converged = self.good_count >= 8          # False: ALIGN gave up after its timeout
                self.align_time = t - self.phase_t0
                self.wrench_tare = inp.wrench.copy()
                self.insert_s = 0.0
                self.adm_offset[:] = 0
                self._goto("INSERT", t)
        elif self.phase == "INSERT":
            self._track_receptacle(inp)
            rel = self.connector_in_receptacle(T_now)
            depth_now = float(rel[0, 3] + self.tip_x)
            depth_goal = self.rec_depth - c["insert_depth_margin"]
            travel = depth_goal + self.funnel_depth + c["standoff"]
            # wrench change since tare, expressed in the receptacle frame
            f_sensor = inp.wrench[:3] - self.wrench_tare[:3]
            r_ft = r_now  # sensor frame == gripper frame; gripper frame and TCP frame share orientation
            f_rec = self.T_rec[:3, :3].T @ (r_ft @ f_sensor)
            axial = -f_rec[0]   # >0 when the socket pushes back against the insertion direction
            free_travel = c["standoff"] - 0.005
            if self.paper:
                # plug waypoint at full depth, reached by P-control; spring compliance on all three axes
                ref = self.segments[-1].ref if self.segments and isinstance(self.segments[-1], WaypointFollower) else T_now
                self.insert_s = float((ref[:3, 3] - self.preinsert_tcp_pose(self.T_rec)[:3, 3]) @ self.T_rec[:3, 0])
                speed = c["approach_speed"] if self.insert_s < free_travel else c["insert_speed"]
                K = c["spring_stiffness"]
                lim = np.array([c["spring_travel_axial"], c["spring_travel_lat"], c["spring_travel_lat"]])
                spring = np.clip(-f_rec / K, -lim, lim)
                if not hasattr(self, "spring_offset"):
                    self.spring_offset = np.zeros(3)
                self.spring_offset += 0.2 * (spring - self.spring_offset)
                base = self.preinsert_tcp_pose(self.T_rec, extra_x=travel)
                base[:3, 3] += self.T_rec[:3, :3] @ self.spring_offset
                self._hold(t, base, speed=speed, tol=c["plug_tol"])
            else:
                speed = c["approach_speed"] if self.insert_s < free_travel else c["insert_speed"]
                if axial < c["insert_force_stop"]:
                    self.insert_s = min(travel, self.insert_s + speed * dt)
                lat_target = np.clip(-f_rec[1:3] / c["admittance_stiffness"], -c["admittance_limit"], c["admittance_limit"])
                self.adm_offset += 0.2 * (lat_target - self.adm_offset)
                base = self.preinsert_tcp_pose(self.T_rec, extra_x=self.insert_s)
                shift = self.T_rec[:3, :3] @ np.array([0.0, *self.adm_offset])
                base[:3, 3] += shift
                self.segments = [MinJerkSegment(t, base, base, 1e-3)]
            plug_reached = False
            if self.paper and isinstance(self.segments[-1], WaypointFollower):
                f = self.segments[-1]
                converged = float(np.linalg.norm(f.wps[-1][:3, 3] - f.ref[:3, 3])) < c["plug_tol"]
                slow = t - self.phase_t0 > travel / c["insert_speed"] + c["waypoint_timeout"]
                plug_reached = self.insert_s > c["standoff"] and (converged or slow)
            if depth_now >= depth_goal - 0.0015 or plug_reached or (
                    self.insert_s >= travel - 1e-4 and t - self.phase_t0 > travel / c["insert_speed"]):
                self._goto("HOLD", t)
            if force > c["abort_force"]:
                self._abort("wrist_force_limit", t)
        elif self.phase == "HOLD":
            if t - self.phase_t0 >= c["hold_time"]:
                if c["release"]:
                    self._goto("RELEASE", t)
                else:
                    self._goto("DONE", t)
        elif self.phase == "RELEASE":
            if t - self.phase_t0 >= 0.5:
                cur = self._traj(t)[0]
                ret = cur.copy()
                ret[:3, 3] += up * 0.08
                self._goto("RETREAT", t)
                self._plan(t, [ret], cur, speed=c["descend_speed"])
        elif self.phase == "RETREAT":
            if self._traj_done(t):
                self._goto("DONE", t)

        # grasp monitoring (gripper opening collapses -> connector lost)
        if self.T_tcp_conn is not None and self.phase in ("LIFT", "TRANSFER", "ALIGN", "INSERT", "HOLD"):
            if inp.gripper_opening < self.conn_width - c["grasp_width_tol"]:
                self._abort("connector_dropped", t)
        if force > c["abort_force"] and self.phase not in ("ABORT",):
            self._abort("wrist_force_limit", t)

        # Cartesian command
        if self.segments:
            target, twist_ff = self._traj(t)
        else:
            target, twist_ff = self.last_target, np.zeros(6)
        if self.phase in ("ABORT", "DONE"):
            target = self.last_target
        self.last_target = target.copy()
        e = np.concatenate([target[:3, 3] - p_now, log_so3(target[:3, :3] @ r_now.T)])
        # tracking error = commanded minus measured pose; the residual's own offset is not an error
        e_cmd = e[:3] if residual_offset is None else e[:3] + residual_offset[:3]
        # the pose the arm is actually asked to reach (baseline target + residual offset): the reference for the
        # tracking-error metric and the stability monitor, so a deliberate correction is not counted as error
        self.track_target = target.copy()
        if residual_offset is not None:
            self.track_target[:3, 3] += residual_offset[:3]
            self.track_target[:3, :3] = exp_so3(residual_offset[3:]) @ self.track_target[:3, :3]
        if np.linalg.norm(e_cmd) > c["tracking_abort"]:
            self.track_bad_t += dt
            if self.track_bad_t > 0.3:
                self._abort("tracking_error", t)
        else:
            self.track_bad_t = 0.0
        if self.phase not in ("CLOSE", "RELEASE") and not self.paper:
            self.integral[:3] = clip_norm(self.integral[:3] + c["ki_pos"] * e[:3] * dt, c["integral_limit_pos"])
            self.integral[3:] = clip_norm(self.integral[3:] + c["ki_rot"] * e[3:] * dt, c["integral_limit_rot"])
        cmd = target.copy()
        cmd[:3, 3] += self.integral[:3]
        cmd[:3, :3] = exp_so3(self.integral[3:]) @ cmd[:3, :3]
        if residual_offset is not None:
            cmd[:3, 3] += residual_offset[:3]
            cmd[:3, :3] = exp_so3(residual_offset[3:]) @ cmd[:3, :3]
        q_new, _, _, _ = self.kin.ik(cmd[:3, 3], cmd[:3, :3], self.q_cmd, posture=self.q_posture,
                                     iters=c["ik_iters"], null_gain=0.02)
        dq = np.clip(q_new - self.q_cmd, -c["max_joint_speed"] * dt, c["max_joint_speed"] * dt)
        self.q_cmd = self.q_cmd + dq
        # joint velocity feed-forward (removes PD servo lag): qd = J^+ * twist of the trajectory
        if self.phase in ("ABORT", "DONE", "CLOSE", "HOLD", "RELEASE"):
            qd_ff = np.zeros(7)
        else:
            j = self.kin.jacobian(self.q_cmd)
            qd_ff = j.T @ np.linalg.solve(j @ j.T + 1e-4 * np.eye(6), twist_ff)
            qd_ff = np.clip(qd_ff, -c["max_joint_speed"], c["max_joint_speed"])
        tau = self.kin.gravity_torque(inp.q, inp.gravity_base, self.net_mass)
        info = {"target": target, "tcp": T_now, "track_err": float(np.linalg.norm(e_cmd)),
                "integral": self.integral.copy(), "insert_s": self.insert_s, "abort_reason": self.abort_reason}
        return ControlOutput(self.q_cmd.copy(), tau, qd_ff, bool(self.grip_closed), self.phase, info)
