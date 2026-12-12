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

"""Gymnasium environment: classical controller + optional residual RL for underwater cable insertion."""
from __future__ import annotations

import math
import time
from collections import deque
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from .config import MODEL_DIR, load_task
from .disturbances import DisturbanceManager, load_disturbance_config
from .controller import PHASES, ClassicalController, ControlInput
from .geometry import exp_so3, inv_T, log_so3, make_T, mat_to_quat, quat_to_mat, rot_z
from .kinematics import ArmKinematics
from .perception import MJ_TO_CV, GroundTruthLabeler, KeypointPnPEstimator, PerfectDetector
from .physics import MENAGERIE_HOME, LabPhysics
from .stability import StabilityMonitor

DOF_INDEX = {"x": 0, "y": 1, "z": 2, "roll": 3, "pitch": 4, "yaw": 5}
READY_TCP_BASE = np.array([0.50, 0.0, 0.15])
READY_R = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])


def _uniform(rng, spec, default=0.0):
    if spec is None:
        return default
    if isinstance(spec, (int, float)):
        return float(spec)
    return float(rng.uniform(spec[0], spec[1]))


# privileged features appended to the observation for the critic only (asymmetric actor-critic)
PRIV_DIM = 26
# observation history: the estimated plug pose in the receptacle frame (6) and the wrist wrench (6) at the last
# `residual.history` decisions, so the policy can see how the misalignment and the contact evolve (wave motion)
# observation layout: phase one-hot, tracking error (6), integral (6), connector (6), receptacle (6), then the plug
# pose in the receptacle frame (6) and the wrist wrench (6) -> both start at OBS_IN_REC (checked in _observation)
OBS_IN_REC = len(PHASES) + 24
HIST_SLICE = slice(OBS_IN_REC, OBS_IN_REC + 12)


class CableInsertionEnv(gym.Env):
    GRASP_PHASES = ("PREGRASP", "DESCEND", "CLOSE", "LIFT", "TRANSFER")
    metadata = {"render_modes": ["human", "rgb_array", "record"], "render_fps": 50}

    def __init__(self, task: dict | str | Path | None = None, model_dir: str | Path = MODEL_DIR,
                 randomization: str = "nominal", residual: bool | None = None, estimator: str | None = None,
                 render_mode: str | None = None, render_camera: str | None = None, seed: int | None = None,
                 disturbances: str | dict | None = None, disturbance_config: str | Path | dict | None = None,
                 disturbance_scale: float | dict | None = None):
        super().__init__()
        self.task = task if isinstance(task, dict) else load_task(task)
        self.physics = LabPhysics(model_dir)
        self.meta = self.physics.meta
        self.model, self.data = self.physics.model, self.physics.data
        self.kin = ArmKinematics(self.physics)
        self.labeler = GroundTruthLabeler(self.physics)
        self.render_mode = render_mode
        self.render_camera = render_camera
        self._viewer = None
        self._renderer = None
        self._rec = None                 # render_mode "record": video writer state (start_recording)
        self.render_speed = 1.0          # human viewer: 1 = real time, 0 = as fast as possible
        self.render_note = None          # extra line in the viewer status box
        self._pace = None
        self._overlay_cache = (-1, None)

        sim = self.meta["config"]["simulation"]
        self.dt_phys = float(self.model.opt.timestep)
        self.n_sub = max(1, int(round(1.0 / (float(sim["control_hz"]) * self.dt_phys))))
        self.dt = self.n_sub * self.dt_phys
        self.settle_time = float(sim.get("settle_time", 2.0))
        self.max_steps = int(self.task["episode"]["max_time"] / self.dt)
        # "mix:train,train_wide" (training): every episode draws one of the listed profiles (fixed per seed)
        self.profile_choices = None
        if isinstance(randomization, str) and randomization.startswith("mix:"):
            self.profile_choices = [x for x in randomization[4:].split(",") if x]
            randomization = self.profile_choices[0]
        self.profile_name = randomization
        self.profile = (self.task.get("randomization") or {}).get(randomization) or {}
        self.gamma = float((self.task.get("rl") or {}).get("gamma", 0.99))     # for the potential-based shaping

        res = self.task.get("residual", {})
        self.residual_enabled = bool(res.get("enabled", False)) if residual is None else bool(residual)
        self.res_dofs = [DOF_INDEX[d] for d in res.get("dofs", ["x", "y", "z", "yaw"])]
        self.res_scale = np.array([res.get("scale_pos", 0.015) if i < 3 else math.radians(res.get("scale_rot_deg", 4.0))
                                   for i in self.res_dofs])
        sg = res.get("scale_pos_grasp")                 # optional larger position limit before ALIGN
        self.res_scale_grasp = None
        if sg:
            self.res_scale_grasp = self.res_scale.copy()
            self.res_scale_grasp[[k for k, d in enumerate(self.res_dofs) if d < 3]] = float(sg)
        # option B: the residual also sets the controller's time scale (slow down / pause) and the arm's stiffness
        self.res_timing = bool(res.get("timing", False))
        self.res_stiff = bool(res.get("stiffness", False))
        self.timing_range = [float(v) for v in res.get("timing_range", [0.0, 1.25])]
        self.stiff_range = [float(v) for v in res.get("stiffness_range", [0.5, 2.0])]
        self.n_act = len(self.res_dofs) + int(self.res_timing) + int(self.res_stiff)
        self.res_phases = set(res.get("active_phases", []))
        self.res_smooth = float(res.get("smoothing", 0.5))
        self.res_frame = res.get("frame", "base")      # base | receptacle
        fp = res.get("receptacle_frame_phases")         # phases using the receptacle frame (others: vehicle base frame)
        self.res_frame_phases = tuple(fp) if fp else None
        self.priv_critic = bool(res.get("privileged_critic", False)) and self.residual_enabled
        self.hist_k = int(res.get("history", 0)) if self.residual_enabled else 0
        self.hist = [np.zeros(12) for _ in range(self.hist_k)]
        # the policy acts every `decimation` control steps (5 -> 10 Hz) and its action is held in between
        self.decimation = max(1, int(res.get("decimation", 1))) if self.residual_enabled else 1

        per = self.task.get("perception", {})
        name = estimator or per.get("estimator", "camera_perfect")
        aliases = {"camera_gt": "camera_perfect", "ground_truth": "camera_perfect",
                   "camera_noisy_pnp": "camera_noisy", "noisy_pnp": "camera_noisy"}
        self.estimator_name = aliases.get(name, name)
        if self.estimator_name not in ("camera_perfect", "camera_noisy", "oracle_3d"):
            raise ValueError(f"unknown perception.estimator {name!r} (camera_perfect | camera_noisy | oracle_3d)")
        self.cameras = list(per.get("cameras", ["hull_camera"]))
        self.detector = PerfectDetector()
        self.cam_period = 1.0 / float(per.get("rate_hz", 15.0))
        self.base_latency = float(per.get("latency", 0.0))
        self.min_kp = int(per.get("min_keypoints", 4))
        # landmark hold: while the receptacle is hidden (usually behind the gripper and plug in front of the
        # mouth), its last camera estimate is kept in the vehicle's odometry frame and carried along with
        # the vehicle motion (as the panel landmark in Palomeras et al. 2016). 0 = off.
        self.landmark_hold = float(per.get("landmark_hold_s", 10.0))
        self.fresh_age = float(per.get("fresh_age_s", 0.3))
        self.noisy_cfg = per.get("noisy_pnp", {})

        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.n_act,), dtype=np.float32)
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(self._obs_dim(),), dtype=np.float32)

        # nominal values for randomization / controller model
        m = self.model
        self.nom_gain = m.actuator_gainprm[self.physics.arm_aids, 0].copy()
        self.nom_bias = m.actuator_biasprm[self.physics.arm_aids, :3].copy()
        self.nom_fluid = m.geom_fluid.copy()
        self.nom_density = float(m.opt.density)
        self.nom_current = m.opt.wind.copy()
        self.nom_net_mass = self.physics.net_mass(self.nom_density)
        self.nom_base_pos = self.data.mocap_pos[self.physics.base_mid].copy()
        self.nom_base_quat = self.data.mocap_quat[self.physics.base_mid].copy()
        rid = self.physics.receptacle_bid
        self.rec_mid = int(m.body_mocapid[rid])
        self.nom_rec_pos = self.data.mocap_pos[self.rec_mid].copy()
        self.nom_rec_quat = self.data.mocap_quat[self.rec_mid].copy()
        self.T_tcp_wristcam_cv = None
        self.T_base_hullcam_cv = None
        self._settled_state = None
        # modular underwater disturbances (config/disturbances.yaml); `disturbances` overrides the
        # YAML switches: "all" | "none" | "name1,name2" | "+name,-name" | {name: bool}
        dcfg = disturbance_config if isinstance(disturbance_config, dict) else load_disturbance_config(disturbance_config)
        # "mix:<p_calm>:<p_partial>" (training only): every episode draws calm water (no disturbances) with
        # p_calm, all disturbances with the VARIABLE ones (disturbances.yaml: variable) at a random severity 0.3-1
        # with p_partial (the others always run at their nominal strength), else all disturbances at full severity
        # "mix:<p_calm>:<p_partial>:<set>" does the same with the disturbance set <set> (e.g. steady_current)
        # in place of all of them; "<setA>|<setB>|..." draws one of the sets per disturbed episode (uniformly; repeat
        # a set to weight it), e.g. steady_current|steady_current,base_coupling. set_dist_mix() changes it between
        # episodes (curriculum).
        self.dist_mix = None
        if isinstance(disturbances, str) and disturbances.startswith("mix"):
            disturbances = self._parse_dist_mix(disturbances)
        # disturbance_scale: severity factor s (1 = as configured, 0 = off, >1 = harsher), float or
        # {plug-in or level: s}; used for robustness-margin sweeps
        self.dist = DisturbanceManager(self.physics, dcfg, disturbances, disturbance_scale)
        # closed-loop stability monitor (stable / marginal / unstable), task.yaml -> stability
        self.stab = StabilityMonitor(self, self.task.get("stability"))
        self.ready_q = self._solve_ready_pose()
        self._init_seed = seed

    # setup
    def _solve_ready_pose(self) -> np.ndarray:
        q, ok, ep, er = self.kin.ik(READY_TCP_BASE, READY_R, MENAGERIE_HOME, posture=MENAGERIE_HOME, iters=400)
        if not ok:
            raise RuntimeError(f"Ready pose unreachable (err {ep:.4f} m, {er:.4f} rad)")
        return q

    def _obs_dim(self) -> int:
        n = len(PHASES) + 6 + 6 + 6 + 6 + 6 + 6 + 1 + 7 + 7 + 3 + 2 + self.n_act
        return n + 12 * self.hist_k + (PRIV_DIM if self.priv_critic else 0)

    def _settle(self):
        """Robot at the ready pose, gripper open, cables come to rest."""
        dt0 = float(self.model.opt.timestep)
        err = None
        for k, (scale, eps) in enumerate(((1.0, 0.0), (1.0, 1e-4), (0.5, 1e-3), (0.25, 1e-3))):
            self.model.opt.timestep = dt0 * scale
            try:
                self._settle_once(dt0 * scale, eps, k)
                if k:
                    print(f"  (settle needed retry {k}: cable shape perturbed by {eps:g} rad, time step "
                          f"{dt0 * scale * 1000:.2f} ms - this scene is close to numerically unstable)", flush=True)
                return
            except FloatingPointError as exc:
                err = exc
            finally:
                self.model.opt.timestep = dt0
        raise err

    def _settle_once(self, dt: float, eps: float = 0.0, k: int = 0):
        p = self.physics
        mujoco.mj_resetData(self.model, self.data)
        p.set_base_pose(self.nom_base_pos, self.nom_base_quat, teleport=True)
        p.set_water(self.nom_density, None, self.nom_current)
        p.set_arm_qpos(self.ready_q)
        self.data.qpos[p.finger_qadr] = self.meta["robot"]["finger_open_q"]
        p.set_gripper(False)
        cable_jnts = [j for j in range(self.model.njnt)
                      if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j) or "").startswith(
                          tuple(c["name"] for c in self.meta["cables"]))]
        if eps > 0:
            rng = np.random.default_rng(1000 + k)
            for j in cable_jnts:
                a = self.model.jnt_qposadr[j]
                if self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL:
                    q = self.data.qpos[a:a + 4].copy()
                    dq = mat_to_quat(exp_so3(rng.normal(0, eps, 3)))
                    out = np.zeros(4)
                    mujoco.mju_mulQuat(out, q, dq)
                    self.data.qpos[a:a + 4] = out / np.linalg.norm(out)
                elif self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                    self.data.qpos[a] += rng.normal(0, eps)
        mujoco.mj_forward(self.model, self.data)
        damp0 = self.model.dof_damping.copy()
        cable_dofs = np.array([self.model.jnt_dofadr[j] for j in cable_jnts])
        g = np.array([0, 0, -9.81])
        n = int(round(self.settle_time / dt))
        n_sub = max(1, int(round(self.n_sub * self.dt_phys / dt)))
        bad0 = p.instability_count()
        try:
            for i in range(n):
                # heavy damping first (quasi-static settling), then physical damping
                if cable_dofs.size:
                    self.model.dof_damping[cable_dofs] = damp0[cable_dofs] * (30.0 if i < n * 0.7 else 1.0)
                if i % n_sub == 0:
                    p.set_arm_command(self.ready_q, self.kin.gravity_torque(p.arm_q(), g, self.nom_net_mass))
                mujoco.mj_step(self.model, self.data)
                if p.instability_count() != bad0 or not np.isfinite(self.data.qacc).all():
                    raise FloatingPointError(
                        f"The scene is numerically unstable while settling (t = {i * dt:.3f} s, time step "
                        f"{dt * 1000:.3f} ms).")
        finally:
            self.model.dof_damping[:] = damp0
        self.data.time = 0.0
        self._settled_state = p.get_state()
        pen, where = p.max_penetration()
        self.settle_report = {"max_penetration": pen, "where": where}

    # randomization
    def _apply_randomization(self, rng: np.random.Generator):
        prof, m, p = self.profile, self.model, self.physics
        # sea-water density at the site (currents, waves, hydrodynamics ... are disturbance plug-ins)
        dens = _uniform(rng, prof.get("water_density"), self.nom_density)
        p.set_water(dens, None, self.nom_current)
        # servos (unknown to the controller)
        gs = prof.get("servo_gain_scale")
        scale = rng.uniform(gs[0], gs[1], size=7) if gs else np.ones(7)
        m.actuator_gainprm[p.arm_aids, 0] = self.nom_gain * scale
        m.actuator_biasprm[p.arm_aids, 1] = self.nom_bias[:, 1] * scale
        self.rand_gain = m.actuator_gainprm[p.arm_aids, 0].copy()
        self.rand_bias = m.actuator_biasprm[p.arm_aids, 1:3].copy()
        # UUV station-keeping set-point offset (where the vehicle parked relative to the structure)
        off = _uniform(rng, prof.get("uuv_offset_pos"), 0.0)
        a = rng.uniform(0, 2 * math.pi)
        e = rng.normal(size=3)
        off_vec = off * np.array([math.cos(a), math.sin(a), 0.3 * e[2]])
        yaw = math.radians(_uniform(rng, prof.get("uuv_offset_yaw_deg"), 0.0)) * rng.choice([-1, 1])
        self.base_pos0 = self.nom_base_pos + off_vec
        self.base_R0 = rot_z(yaw) @ quat_to_mat(self.nom_base_quat)
        self._set_base(self.base_pos0, self.base_R0, teleport=True)
        # receptacle placement error
        ro = _uniform(rng, prof.get("receptacle_offset"), 0.0)
        ra = rng.uniform(0, 2 * math.pi)
        # receptacle_yaw_deg: [lo, hi] magnitude with a random sign (as the vehicle yaw), so an ood band [5, 7]
        # never overlaps a training range [0, 5]
        ryaw_mag = _uniform(rng, prof.get("receptacle_yaw_deg"), 0.0)
        ryaw = math.radians(abs(ryaw_mag) * (1.0 if rng.random() < 0.5 else -1.0))
        self.data.mocap_pos[self.rec_mid] = self.nom_rec_pos + ro * np.array([math.cos(ra), math.sin(ra), 0.0])
        self.data.mocap_quat[self.rec_mid] = mat_to_quat(rot_z(ryaw) @ quat_to_mat(self.nom_rec_quat))
        # perception
        self.latency = self.base_latency + _uniform(rng, prof.get("latency"), 0.0)
        if self.estimator_name == "camera_noisy":
            sig = _uniform(rng, prof.get("sigma_px"), float(self.noisy_cfg.get("sigma_px", 0.8)))
            self.estimator = KeypointPnPEstimator(self.labeler.keypoints, sigma_px=sig,
                                                  keypoint_dropout=float(self.noisy_cfg.get("keypoint_dropout", 0.05)),
                                                  frame_dropout=float(self.noisy_cfg.get("frame_dropout", 0.02)),
                                                  min_keypoints=max(5, self.min_kp))
        else:   # camera_perfect: exact pixels, the pose is still re-derived by PnP on the controller side
            self.estimator = KeypointPnPEstimator(self.labeler.keypoints, min_keypoints=self.min_kp)
        self.rand_info = {"water_density": dens,
                          "servo_gain_scale": scale.tolist(), "uuv_offset": off_vec.tolist(),
                          "uuv_yaw_deg": math.degrees(yaw), "receptacle_offset": ro,
                          "receptacle_yaw_deg": math.degrees(ryaw), "latency": self.latency}

    def set_profile_choices(self, choices):
        """Curriculum: the profiles the following episodes draw from (fixed per seed), e.g. [nominal, train]."""
        self.profile_choices = [c for c in choices if c] or None

    def _parse_dist_mix(self, spec: str) -> str:
        parts = (spec.split(":", 3) + ["", "", ""])[1:4]
        self.dist_mix = (float(parts[0] or 0.25), float(parts[1] or 0.25))
        self.dist_mix_sets = [s for s in (parts[2] or "all").split("|") if s]
        self.dist_mix_set = self.dist_mix_sets[0]
        return self.dist_mix_set

    def set_dist_mix(self, spec: str):
        """Curriculum: the per-episode disturbance mix of the following episodes ("mix:..." as above)."""
        if not str(spec).startswith("mix"):
            raise ValueError(f"set_dist_mix needs a 'mix:...' spec, got {spec!r}")
        self._parse_dist_mix(str(spec))

    def set_disturbances(self, disturbances: str | dict | None = None, scale: float | dict | None = None):
        """Switch disturbance plug-ins / severity between episodes (takes effect at the next reset)."""
        self.dist.configure(disturbances, scale)

    def _set_base(self, pos, rot, teleport: bool = False):
        self.physics.set_base_pose(pos, mat_to_quat(rot), teleport=teleport)

    # gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed if seed is not None else self._init_seed)
        self._init_seed = None
        self.hist = [np.zeros(12) for _ in range(self.hist_k)]
        if self._settled_state is None:
            self._settle()
        self.physics.set_state(self._settled_state)
        if self.profile_choices:
            self.profile_name = self.profile_choices[int(self.np_random.integers(len(self.profile_choices)))]
            self.profile = (self.task.get("randomization") or {}).get(self.profile_name) or {}
        self._apply_randomization(self.np_random)
        if self.dist_mix is not None:
            u, (pc, pp) = float(self.np_random.random()), self.dist_mix
            if len(self.dist_mix_sets) > 1:            # (only then: one-set mixes keep their random streams)
                self.dist_mix_set = self.dist_mix_sets[int(self.np_random.integers(len(self.dist_mix_sets)))]
            if u < pc:
                self.dist.configure("none", 1.0)
            elif u < pc + pp:
                self.dist.configure(self.dist_mix_set, float(self.np_random.uniform(0.3, 1.0)))
            else:
                self.dist.configure(self.dist_mix_set, 1.0)
        self.dist.reset(self.np_random, self.profile_name)
        mujoco.mj_forward(self.model, self.data)
        p = self.physics
        self.stab.reset()
        self._preroll_diverged = False
        self._dead = False               # numerically diverged: no further physics this episode
        self._pace = None
        self.terminal = None
        self.t = 0.0
        # ground-truth labels are defined from the start (an episode can end at its first step, e.g. when
        # the disturbed system already diverged in the pre-roll); NaN = not measured
        self.gt = {"tip_depth": math.nan, "lateral": math.nan, "angle_deg": math.nan, "socket_force": 0.0,
                   "pads": (False, False), "robot_env_contact": [], "max_penetration": 0.0}
        if self.dist.any_enabled() and self.dist.pre_roll > 0:
            try:
                div = self._pre_roll(self.dist.pre_roll)
            except FloatingPointError:
                self.stab.mark_numerical_divergence()
                div = "sim_diverged"
            if div:
                # the disturbed system lost control before the task started: restore a finite state and
                # end the episode at the first step as "unstable:<what>_preroll"
                self._preroll_diverged = div
                if div == "sim_diverged":
                    self.physics.set_state(self._settled_state)
                    self.data.xfrc_applied[:] = 0.0
                    mujoco.mj_forward(self.model, self.data)
            self.data.time = 0.0
        self.T_tcp_wristcam_cv = self.kin.tcp_to_wrist_camera(self.ready_q) @ make_T(MJ_TO_CV, np.zeros(3))
        self.T_base_hullcam_cv = self.kin.base_to_camera("hull_camera", self.ready_q) @ make_T(MJ_TO_CV, np.zeros(3))
        self.controller = ClassicalController(self.kin, self.meta, self.task.get("controller"), self.nom_net_mass)
        self.estimates = {"connector": None, "receptacle": None}
        self.est_time = {"connector": -math.inf, "receptacle": -math.inf}
        self.est_tcp = {"connector": None, "receptacle": None}
        self.est_odom = {"connector": None, "receptacle": None}
        self.pending = deque()
        self.last_detections = {}
        self.next_cam_t = 0.0
        self.t = 0.0
        self.steps = 0
        self.prev_action = np.zeros(self.n_act)
        self.res_offset = np.zeros(6)
        self.ctrl_t = 0.0                            # controller clock (= self.t unless the timing action slows it)
        self.time_scale, self.stiff_scale = 1.0, 1.0
        self.success_count = 0
        self.robot_contact_t = 0.0
        self.max_pen = 0.0
        self.max_socket_force = 0.0
        self.max_phase = 0                           # furthest controller phase reached (index in PHASES)
        self.ins_lat = self.ins_ang = None           # true plug offset / tilt when INSERT starts
        self.milestones = set()
        self.terminal = None
        self.inhand_ref = None
        self.inhand_slip = (0.0, 0.0)
        self.metrics = {"control_effort": 0.0, "residual_effort": 0.0, "track_err_sum": 0.0}
        self._perceive(force=True)
        self._last_inp = self._control_input()
        self._potential = self._phi()
        self._align_pot = self._phi_align()
        self.reward_parts = {k: 0.0 for k in ("progress", "align", "action", "force", "milestone", "terminal")}
        self._last_obs = self._observation()
        return self._last_obs, self._info()

    def _pre_roll(self, duration: float):
        """Let the disturbed system reach a steady state before the task starts (the vehicle has been station keeping
        in the current for a while; cables have settled under the new buoyancy)."""
        p = self.physics
        n_ctrl = int(round(duration / self.dt))
        g_w = self.model.opt.gravity
        pr, rr = self.kin.fk(self.ready_q)
        T_ready = make_T(rr, pr)                   # the held pose: reference for the stability monitor
        bad0 = p.instability_count()
        div = None
        for k in range(n_ctrl):
            t0 = -duration + k * self.dt
            _, R_wb = p.base_pose()
            p.set_arm_command(self.ready_q, self.kin.gravity_torque(p.arm_q(), R_wb.T @ g_w, self.nom_net_mass))
            self.dist.control(t0, self.dt)
            for i in range(self.n_sub):
                self.dist.substep(t0 + i * self.dt_phys, self.dt_phys)
                mujoco.mj_step(self.model, self.data)
            if p.instability_count() != bad0 or not np.all(np.isfinite(self.data.qpos)):
                raise FloatingPointError("Simulation became unstable during the disturbance pre-roll")
            # the pre-roll is a regulation test under disturbance: monitored like the task itself
            div = self.stab.record(None, target=T_ready, t=t0 + self.dt, socket_force=0.0)
            if self.render_mode in ("human", "record"):
                self.render(t=t0 + self.dt, phase="PRE-ROLL (warm-up, arm holds its pose)")
            if div:
                break
        self.data.time = 0.0
        for pl in self.dist.plugins.values():
            pl.stats = {}
        return div if n_ctrl > 0 else None

    def step(self, action):
        """One policy step: `decimation` control steps of 20 ms with the same residual action, rewards summed."""
        if self.hist_k:                      # features of the previous decision enter the history
            self.hist = [np.asarray(self._last_obs[HIST_SLICE], float)] + self.hist[:-1]
        total = 0.0
        for _ in range(self.decimation):
            obs, r, term, trunc, info = self._step_once(action)
            total += r
            if term or trunc:
                break
        # potential-based shaping per decision: gamma * phi(s') - phi(s), with phi = 0 in a terminal state
        # (Ng, Harada & Russell 1999), so it cannot change which policy is best. It was phi(s') - phi(s) per control
        # step, which adds (1 - gamma) * phi(s') <= 0 every decision: a time penalty proportional to the distance to
        # go, as large as the reward for 1 cm of progress, that made failing early cheaper than continuing.
        rw = self.task["reward"]
        phi, phi_a = (0.0, 0.0) if term else (self._phi(), self._phi_align())
        shaped = {"progress": rw["progress"] * (self.gamma * phi - self._potential),
                  "align": rw.get("align", 0.0) * (self.gamma * phi_a - self._align_pot)}
        self._potential, self._align_pot = phi, phi_a
        for k, v in shaped.items():
            self.reward_parts[k] += v
        return obs, total + sum(shaped.values()), term, trunc, info

    def _step_once(self, action):
        a = np.zeros(self.n_act)
        if self.residual_enabled:
            v = np.clip(np.asarray(action, float).reshape(-1), -1, 1)
            a[:min(len(v), self.n_act)] = v[:self.n_act]       # a shorter action (e.g. the linear correction) is padded
        ctrl = self.controller
        nd = len(self.res_dofs)
        s_time, k_stiff = 1.0, 1.0
        if self.residual_enabled and ctrl.phase in self.res_phases:
            target = np.zeros(6)
            scale = self.res_scale
            if self.res_scale_grasp is not None and ctrl.phase in self.GRASP_PHASES:
                scale = self.res_scale_grasp          # more authority where the arm lags most (DESCEND, grasp)
            target[self.res_dofs] = a[:nd] * scale
            i = nd
            if self.res_timing:                       # a = 0 -> 1 (baseline), -1 -> lowest (0 = pause), +1 -> highest
                lo, hi = self.timing_range
                s_time = 1.0 + a[i] * ((1.0 - lo) if a[i] < 0 else (hi - 1.0))
                i += 1
            if self.res_stiff:                        # a = 0 -> 1, +-1 -> the range ends (log scale)
                lo, hi = self.stiff_range
                k_stiff = math.exp(a[i] * (math.log(hi) if a[i] >= 0 else -math.log(lo)))
            if self.res_frame == "receptacle" and ctrl.T_rec is not None and \
                    (self.res_frame_phases is None or ctrl.phase in self.res_frame_phases):
                # x = insertion axis, y / z = sideways, yaw = about the receptacle z axis (estimated receptacle pose)
                R = ctrl.T_rec[:3, :3]
                target[:3], target[3:] = R @ target[:3], R @ target[3:]
            self.res_offset = self.res_smooth * self.res_offset + (1 - self.res_smooth) * target
        else:
            self.res_offset *= self.res_smooth
            a = np.zeros_like(a)        # the action does nothing in this phase: no penalty, not counted
        p = self.physics
        if self.res_stiff:                            # servo stiffness x k, damping x sqrt(k): same damping ratio
            m = self.model
            m.actuator_gainprm[p.arm_aids, 0] = self.rand_gain * k_stiff
            m.actuator_biasprm[p.arm_aids, 1] = self.rand_bias[:, 0] * k_stiff
            m.actuator_biasprm[p.arm_aids, 2] = self.rand_bias[:, 1] * math.sqrt(k_stiff)
        self.time_scale, self.stiff_scale = s_time, k_stiff
        inp = self._control_input()
        if self.res_timing:                           # the controller's plan advances by s * dt (0 = it waits)
            inp.t, inp.t_real = self.ctrl_t, self.t
            out = ctrl.act(inp, s_time * self.dt, self.res_offset if self.residual_enabled else None)
            self.ctrl_t += s_time * self.dt
        else:
            out = ctrl.act(inp, self.dt, self.res_offset if self.residual_enabled else None)
        p.set_arm_command(out.q_cmd, out.tau_ff, out.qd_ff)
        p.set_gripper(out.close_gripper, self.dt)
        first_terminal = self.terminal          # once an episode has ended, its outcome is frozen (the
        #                                          scripts may keep stepping to WATCH what happens next)
        diverged = self._dead or self._preroll_diverged == "sim_diverged"
        if not diverged:
            self.dist.control(self.t, self.dt)
            bad0 = p.instability_count()
            for i in range(self.n_sub):
                self.dist.substep(self.t + i * self.dt_phys, self.dt_phys)
                mujoco.mj_step(self.model, self.data)
                # MuJoCo resets the state after a NaN step, so check its warning counter, not the state
                if p.instability_count() != bad0 or not np.all(np.isfinite(self.data.qacc)):
                    diverged = True
                    break
        if diverged or not np.all(np.isfinite(self.data.qpos)):
            # Numerical divergence = loss of stability of the simulated closed loop: end the episode as a
            # failure (observation of the last finite state) instead of crashing the run / training.
            if not self._dead:
                if self._preroll_diverged == "sim_diverged":
                    self.terminal = ("unstable:sim_diverged_preroll", False)
                else:
                    self.stab.mark_numerical_divergence()
                    self.terminal = ("unstable:sim_diverged", False)
                    self.physics.set_state(self._settled_state)  # keep MjData finite for rendering / reset
                    self.data.xfrc_applied[:] = 0.0
                    mujoco.mj_forward(self.model, self.data)
                self._dead = True
            if first_terminal is not None:
                self.terminal = first_terminal
            self.t += self.dt
            self.steps += 1
            return self._last_obs, float(self.task["reward"]["failure"]), True, False, self._info()
        self.t += self.dt
        self.steps += 1
        self._perceive()
        self.metrics["control_effort"] += float(np.sum(np.square(self.data.actuator_force[p.arm_aids]))) * self.dt
        self.metrics["residual_effort"] += float(np.sum(np.square(a))) * self.dt
        self.metrics["track_err_sum"] += out.info["track_err"]

        if ctrl.phase in PHASES:
            self.max_phase = max(self.max_phase, PHASES.index(ctrl.phase))
        if ctrl.phase == "INSERT" and self.ins_lat is None:
            rel = self.gt_connector_in_receptacle()
            tip = rel[:3, 3] + rel[:3, 0] * ctrl.tip_x
            self.ins_lat = float(np.linalg.norm(tip[1:3]))
            self.ins_ang = math.degrees(float(np.linalg.norm(log_so3(rel[:3, :3]))))
        reward, terminated = self._evaluate(a, out)
        if self._preroll_diverged and first_terminal is None:
            # lost control already in the pre-roll (e.g. the vehicle tipped over): the physics keeps running
            # (so it can be watched), but the episode is over at its first step
            self.terminal = (f"unstable:{self._preroll_diverged}_preroll", False)
            terminated = True
        truncated = (not terminated) and self.steps >= self.max_steps
        if truncated:
            self.terminal = ("timeout", False)
        if first_terminal is not None:
            self.terminal = first_terminal
            terminated, truncated = first_terminal[0] != "timeout", first_terminal[0] == "timeout"
        self.prev_action = a
        if self.render_mode in ("human", "record"):
            self.render()
        self._last_obs = self._observation()
        return self._last_obs, reward, terminated, truncated, self._info()

    # perception
    def _perceive(self, force: bool = False):
        """Update the controller's object estimates."""
        if self.estimator_name == "oracle_3d":
            p = self.physics
            pb, rb = p.base_pose()
            T_bw = inv_T(make_T(rb, pb))
            p_tcp, r_tcp = self.kin.fk(p.arm_q())
            turbid = self.dist.plugins["turbidity"].active
            sensor = p.camera_pose("hull_camera")[0] if turbid else None
            for obj, bid in (("connector", p.connector_bid), ("receptacle", p.receptacle_bid)):
                po, ro = p.body_pose(bid)
                T_wo = make_T(ro, po)
                if turbid:   # turbidity: distance-dependent detection, noise and backscatter outliers
                    T_wo = self.dist.corrupt_pose(T_wo, float(np.linalg.norm(po - sensor)), self.np_random)
                    if T_wo is None:
                        continue
                self.estimates[obj] = T_bw @ T_wo
                self.est_time[obj] = self.t
                self.est_tcp[obj] = make_T(r_tcp, p_tcp)
                self.est_odom[obj] = self._odometry()
            return
        if force or self.t + 1e-9 >= self.next_cam_t:
            self.next_cam_t = self.t + self.cam_period
            q = self.physics.arm_q()
            p_tcp, r_tcp = self.kin.fk(q)
            T_base_tcp = make_T(r_tcp, p_tcp)
            T_odom = self._odometry()
            for cam in self.cameras:
                labels = self.labeler.label(cam, objects=("connector", "receptacle"))
                labels = self.dist.degrade_labels(labels, None, self.np_random)
                dets = self.detector.detect(labels, objects=("connector", "receptacle"))
                self.last_detections[cam] = dets
                T_base_cam = (self.T_base_hullcam_cv if cam == "hull_camera" else T_base_tcp @ self.T_tcp_wristcam_cv)
                for obj in ("connector", "receptacle"):
                    est = self.estimator.estimate(dets.get(obj), labels.K, self.np_random)
                    if est is not None:
                        self.pending.append((self.t + self.latency, self.t, cam, obj, T_base_cam @ est.T_cam_obj,
                                             T_base_tcp, T_odom))
        keep = deque()
        best = {}
        while self.pending:
            item = self.pending.popleft()
            if item[0] <= self.t + 1e-9:
                deliver_t, stamp, cam, obj, T, T_tcp, T_od = item
                prev = best.get(obj)
                # prefer the wrist camera (closer, more accurate) when both are available for the same frame
                if prev is None or stamp > prev[1] or (stamp == prev[1] and cam == "wrist_camera"):
                    best[obj] = (T, stamp, T_tcp, T_od)
            else:
                keep.append(item)
        self.pending = keep
        for obj, (T, stamp, T_tcp, T_od) in best.items():
            self.estimates[obj] = T
            self.est_time[obj] = stamp
            self.est_tcp[obj] = T_tcp
            self.est_odom[obj] = T_od

    def _odometry(self) -> np.ndarray:
        """Vehicle pose from its own navigation (DVL + INS dead reckoning):"""
        pos, R = self.physics.base_pose()
        bc = self.dist.plugins.get("base_coupling")
        if bc is not None and bc.active and getattr(bc, "jit", None):
            pos = pos + bc.nav_bias[:3]
            R = exp_so3(bc.nav_bias[3:]) @ R
        return make_T(R, pos)

    def _receptacle_for_controller(self):
        """Latest receptacle estimate, its age, and whether it is a landmark prediction (camera estimate too old,
        carried along with the vehicle odometry instead)."""
        T, age = self.estimates["receptacle"], self.t - self.est_time["receptacle"]
        if T is None or age <= self.fresh_age or age > self.landmark_hold or self.est_odom["receptacle"] is None:
            return T, age, False
        T_pred = inv_T(self._odometry()) @ self.est_odom["receptacle"] @ T
        return T_pred, 0.0, True

    def _control_input(self) -> ControlInput:
        p = self.physics
        _, R_wb = p.base_pose()
        g_base = R_wb.T @ self.model.opt.gravity   # IMU attitude
        T_rec, rec_age, rec_pred = self._receptacle_for_controller()
        return ControlInput(
            t=self.t, q=p.arm_q(), qd=p.arm_qd(), gripper_opening=p.gripper_opening(),
            wrench=p.wrist_wrench(), gravity_base=g_base,
            T_base_connector=self.estimates["connector"], T_base_receptacle=T_rec,
            connector_age=self.t - self.est_time["connector"], receptacle_age=rec_age,
            T_base_tcp_at_connector_image=self.est_tcp["connector"], receptacle_predicted=rec_pred)

    # ground truth (privileged)
    def gt_connector_in_receptacle(self) -> np.ndarray:
        p = self.physics
        pc, rc = p.body_pose(p.connector_bid)
        pr, rr = p.body_pose(p.receptacle_bid)
        return inv_T(make_T(rr, pr)) @ make_T(rc, pc)

    def gt_grasp_tcp_world(self) -> np.ndarray:
        p = self.physics
        pc, rc = p.body_pose(p.connector_bid)
        return make_T(rc, pc) @ self.controller.T_conn_tcp

    def _phi(self) -> float:
        """Distance-to-go potential (privileged GT)."""
        p = self.physics
        tcp_p, tcp_r = p.site_pose(p.tcp_sid)
        if "grasped" not in self.milestones:
            g = self.gt_grasp_tcp_world()
            d = np.linalg.norm(g[:3, 3] - tcp_p) + 0.05 * np.linalg.norm(log_so3(g[:3, :3] @ tcp_r.T))
            return -float(d) - 1.0   # the grasp stage is worth one extra metre of progress
        rel = self.gt_connector_in_receptacle()
        depth_goal = self.meta["receptacle"]["depth"] - self.controller.cfg["insert_depth_margin"]
        tip = rel[:3, 3] + rel[:3, 0] * self.controller.tip_x
        d = np.linalg.norm(tip - np.array([depth_goal, 0, 0])) + 0.05 * np.linalg.norm(log_so3(rel[:3, :3]))
        return -float(d)

    def _phi_align(self) -> float:
        """Alignment potential (privileged GT): sideways offset and tilt of the plug relative to the receptacle axis,
        saturated at 20 mm / 10 deg so it only acts close to the receptacle. This is the part the residual can change;
        the depth progress is the baseline's job."""
        if "grasped" not in self.milestones:
            return 0.0
        rel = self.gt_connector_in_receptacle()
        tip = rel[:3, 3] + rel[:3, 0] * self.controller.tip_x
        lateral = float(np.linalg.norm(tip[1:3]))
        angle = math.degrees(float(np.linalg.norm(log_so3(rel[:3, :3]))))
        return -(min(lateral, 0.02) / 0.01 + min(angle, 10.0) / 10.0)

    def _evaluate(self, a: np.ndarray, out) -> tuple[float, bool]:
        p, rw, task = self.physics, self.task["reward"], self.task
        cs = p.contact_summary()
        self.max_pen = max(self.max_pen, cs.max_penetration)
        self.max_socket_force = max(self.max_socket_force, cs.connector_socket_force)
        rel = self.gt_connector_in_receptacle()
        tip_depth = float(rel[0, 3] + self.controller.tip_x)
        # sideways offset at the nose TIP (as the reward, the 'entered' milestone and insert_lat_mm); it was taken
        # at the housing origin, which differs by tip_x * tilt (about 2 mm per degree)
        tip = rel[:3, 3] + rel[:3, 0] * self.controller.tip_x
        lateral = float(np.linalg.norm(tip[1:3]))
        angle = math.degrees(float(np.linalg.norm(log_so3(rel[:3, :3]))))
        self.gt = {"tip_depth": tip_depth, "lateral": lateral, "angle_deg": angle,
                   "socket_force": cs.connector_socket_force, "pads": (cs.pad_left, cs.pad_right),
                   "robot_env_contact": cs.robot_env_contact, "max_penetration": cs.max_penetration}
        # milestones (privileged)
        bonus = 0.0
        if cs.pad_left and cs.pad_right and out.phase in ("LIFT", "TRANSFER") and "grasped" not in self.milestones:
            self.milestones.add("grasped")
            bonus += rw["milestone"]
            if rw.get("rebase_at_grasp", False):     # ABLATION ONLY: the old (wrong) re-base, see below
                self._potential = self._phi()
                self._align_pot = self._phi_align()
            # No re-base of the potentials here: the jump of phi / phi_align at the grasp is paid by the shaping of
            # this decision (gamma * phi(s') - phi(s)), so the shaped return is the unshaped one minus phi(s0) for
            # every trajectory. The re-base skipped the charge of the alignment potential (0 -> about -3) but paid
            # it back at the end of every grasped episode: align * |phi_align(grasp)| * gamma^t_grasp (about 26 of a
            # return of 40 with align 15), whatever happened afterwards, so grasping 1 s earlier was worth as much
            # as succeeding (C-final learnt to break the baseline).
        if "grasped" in self.milestones:
            pc, _ = p.body_pose(p.connector_bid)
            if "lifted" not in self.milestones and pc[2] > self.meta["tray"]["pos"][2] + 0.03:
                self.milestones.add("lifted")
                bonus += rw["milestone"]
            if "entered" not in self.milestones and tip_depth > 0.0 and lateral < 0.004:
                self.milestones.add("entered")
                bonus += rw["milestone"]
        # success: seated and stable
        sc = task["success"]
        depth_goal = self.meta["receptacle"]["depth"] - self.controller.cfg["insert_depth_margin"]
        seated = (abs(tip_depth - depth_goal) <= sc["depth_tolerance"] and lateral <= sc["max_lateral"]
                  and angle <= sc["max_angle_deg"])
        self.success_count = self.success_count + 1 if seated else 0
        terminated = False
        success = False
        need_release = self.controller.cfg.get("release", False)
        if self.success_count * self.dt >= sc["stable_time"] and (not need_release or out.phase == "DONE"):
            if out.phase in ("HOLD", "DONE", "RELEASE", "RETREAT"):
                terminated, success = True, True
                self.terminal = ("success", True)
                if "seated" not in self.milestones:
                    self.milestones.add("seated")
                    bonus += rw["milestone"]
        # failures (privileged labels)
        fc = task["failure"]
        reason = None
        f_min = float(fc.get("robot_collision_force", 0.0))     # 0: any contact counts (default)
        if cs.robot_env_contact and (f_min <= 0.0 or cs.robot_env_force > f_min):
            self.robot_contact_t += self.dt
            if self.robot_contact_t >= fc["robot_collision_time"]:
                reason = "robot_collision:" + cs.robot_env_contact[0]
        else:
            self.robot_contact_t = 0.0
        if cs.connector_socket_force > fc["max_socket_force"]:
            reason = "socket_force_limit"
        if cs.max_penetration > fc["max_penetration"]:
            reason = "physics_penetration"
        if "grasped" in self.milestones and not (cs.pad_left or cs.pad_right) and not need_release:
            reason = "connector_dropped"
        # in-hand slip / twist relative to the pose right after the grasp (privileged)
        pt, rt = p.site_pose(p.tcp_sid)
        pc, rc = p.body_pose(p.connector_bid)
        X = inv_T(make_T(rt, pt)) @ make_T(rc, pc)
        if out.phase == "LIFT" and self.inhand_ref is None:
            self.inhand_ref = X
        if self.inhand_ref is not None and out.phase in ("LIFT", "TRANSFER", "ALIGN", "INSERT", "HOLD"):
            dX = inv_T(self.inhand_ref) @ X
            self.inhand_slip = (float(np.linalg.norm(dX[:3, 3])), math.degrees(float(np.linalg.norm(log_so3(dX[:3, :3])))))
            if self.inhand_slip[0] > fc.get("max_inhand_slip", 0.006) or self.inhand_slip[1] > fc.get("max_inhand_twist_deg", 10.0):
                reason = "connector_twisted_in_grasp"
        if out.phase == "ABORT":
            reason = "controller_abort:" + str(out.info.get("abort_reason"))
        div = self.stab.record(out)          # loss of control (divergence limits) overrides other reasons
        if div:
            reason = "unstable:" + div
        if out.phase == "DONE" and not success and self.success_count == 0:
            reason = "done_but_not_seated"
        if reason and not terminated:
            terminated = True
            self.terminal = (reason, False)
        # reward (the potential-based shaping terms are added per decision in step())
        parts = {"action": -(rw["action"] * float(np.sum(a * a)) + rw["action_rate"] * float(np.sum((a - self.prev_action) ** 2))),
                 "force": -rw["socket_force"] * max(0.0, cs.connector_socket_force - 10.0),
                 "milestone": bonus,
                 "terminal": (rw["success"] if success else rw["failure"]) if terminated else 0.0}
        for k, v in parts.items():
            self.reward_parts[k] += v
        return float(sum(parts.values())), terminated

    # observation / info
    def _observation(self) -> np.ndarray:
        inp = self._control_input()
        ctrl = self.controller
        onehot = np.zeros(len(PHASES))
        onehot[PHASES.index(ctrl.phase)] = 1.0
        p_now, r_now = self.kin.fk(inp.q)
        T_now = make_T(r_now, p_now)
        tgt = ctrl.last_target if ctrl.last_target is not None else T_now
        e_track = np.concatenate([(tgt[:3, 3] - p_now) / 0.02, log_so3(tgt[:3, :3] @ r_now.T) / 0.1])

        def rel(T):
            if T is None:
                return np.zeros(6)
            X = inv_T(T_now) @ T
            return np.concatenate([X[:3, 3] / 0.3, log_so3(X[:3, :3]) / math.pi])

        conn_rel = rel(inp.T_base_connector)
        rec_rel = rel(inp.T_base_receptacle)
        tip = None
        if ctrl.T_tcp_conn is not None and ctrl.T_rec is not None:
            X = ctrl.connector_in_receptacle(T_now)
            tip = X[:3, 3] + X[:3, 0] * ctrl.tip_x
            in_rec = np.concatenate([tip / 0.05, log_so3(X[:3, :3]) / 0.2])
        else:
            in_rec = np.zeros(6)
        w = inp.wrench - ctrl.wrench_tare
        wrench = np.concatenate([w[:3] / 20.0, w[3:] / 2.0])
        qn = (inp.q - self.physics.arm_range.mean(axis=1)) / (0.5 * np.ptp(self.physics.arm_range, axis=1))
        ages = np.clip([inp.connector_age, self.t - self.est_time["receptacle"]], 0, 2.0)   # camera ages (hidden -> grows)
        head = [onehot, e_track, ctrl.integral / np.array([0.02] * 3 + [0.05] * 3), conn_rel, rec_rel]
        assert sum(len(h) for h in head) == OBS_IN_REC, "observation layout changed: update OBS_IN_REC"
        obs = np.concatenate(head + [in_rec, wrench, [inp.gripper_opening / 0.08], qn, inp.qd / 2.0,
                                     inp.gravity_base / 9.81, ages, self.prev_action])
        if self.hist_k:
            obs = np.concatenate([obs] + self.hist)
        if self.priv_critic:
            obs = np.concatenate([obs, self._privileged(tip)])
        return np.clip(obs, -10, 10).astype(np.float32)

    def _privileged(self, tip_est) -> np.ndarray:
        """Ground truth for the critic only (asymmetric actor-critic, Pinto et al. 2018). The actor is given the
        first part of the observation and never these: the deployed policy uses the same inputs as before.
        true plug tip in the receptacle frame (6), estimate minus truth of the tip (3), error of the receptacle
        estimate (3), vehicle base velocity (6), socket contact force (1), both pads on the plug (1), and the sea:
        ambient water velocity (3) and its acceleration (3), so the critic can tell a bad correction from a bad wave."""
        p, ctrl = self.physics, self.controller
        rel = self.gt_connector_in_receptacle()
        tip = rel[:3, 3] + rel[:3, 0] * ctrl.tip_x
        gt_in = np.concatenate([tip / 0.05, log_so3(rel[:3, :3]) / 0.2])
        tip_err = (tip_est - tip) / 0.005 if tip_est is not None else np.zeros(3)
        rec_err = np.zeros(3)
        if ctrl.T_rec is not None:
            pb, rb = p.base_pose()
            pr, rr = p.body_pose(p.receptacle_bid)
            rec_err = (ctrl.T_rec[:3, 3] - (inv_T(make_T(rb, pb)) @ make_T(rr, pr))[:3, 3]) / 0.005
        vel = np.resize(np.asarray(p.data.qvel[p.base_dadr], float), 6) / 0.2
        cs = self.gt
        sea = np.concatenate([np.asarray(getattr(self.dist, "wind", np.zeros(3)), float) / 0.5,
                              np.asarray(getattr(self.dist, "flow_acc", np.zeros(3)), float) / 0.5])
        return np.concatenate([gt_in, tip_err, rec_err, vel, [cs["socket_force"] / 50.0],
                               [float(all(cs["pads"]))], sea])

    def _info(self) -> dict[str, Any]:
        reason, ok = self.terminal if self.terminal else (None, False)
        info = {"phase": self.controller.phase, "t": self.t, "success": bool(ok), "failure_reason": None if ok else reason,
                "profile": self.profile_name,
                "milestones": sorted(self.milestones), "max_penetration": self.max_pen,
                "max_phase": PHASES[self.max_phase], "align_converged": self.controller.align_converged,
                "align_time": self.controller.align_time, "insert_start_lateral": self.ins_lat,
                "insert_start_angle_deg": self.ins_ang,
                "reward_parts": dict(getattr(self, "reward_parts", {})),
                "max_socket_force": self.max_socket_force, "randomization": getattr(self, "rand_info", {}),
                "inhand_slip_m": getattr(self, "inhand_slip", (0.0, 0.0))[0],
                "inhand_twist_deg": getattr(self, "inhand_slip", (0.0, 0.0))[1],
                **getattr(self, "metrics", {})}
        if hasattr(self, "gt"):
            info.update({f"gt_{k}": v for k, v in self.gt.items() if k not in ("pads", "robot_env_contact")})
        info["disturbances"] = self.dist.info()
        if self.terminal is not None and hasattr(self, "stab"):
            info["stability"] = self.stab.info()     # computed once the episode has ended
        return info

    # rendering
    # video recording (no display needed)
    def start_recording(self, path, fps: int = 25, size=(1280, 720)):
        """render_mode="record":"""
        import cv2
        self.stop_recording()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        w, h = size
        g = self.model.vis.global_
        if g.offwidth < w or g.offheight < h:         # off-screen buffer must hold the frame
            g.offwidth, g.offheight = max(g.offwidth, w), max(g.offheight, h)
            if self._renderer is not None:
                self._renderer.close()
                self._renderer = None
        if self._renderer is None or (self._renderer.width, self._renderer.height) != (w, h):
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(self.model, h, w)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError(f"could not open a video writer for {path}")
        self._rec = {"writer": writer, "path": path, "fps": fps, "next_t": -1e9, "frames": 0}

    def stop_recording(self):
        if self._rec is not None:
            self._rec["writer"].release()
            out = (self._rec["path"], self._rec["frames"])
            self._rec = None
            return out
        return None

    def _record_frame(self, t, phase, note):
        import cv2
        rec = self._rec
        if rec is None or t < rec["next_t"]:
            return
        rec["next_t"] = (t if rec["next_t"] < -1e8 else rec["next_t"]) + 1.0 / rec["fps"]
        r = self._renderer
        if self.render_camera:
            r.update_scene(self.data, camera=self.render_camera)
        else:
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [0.6, 0.0, 0.35]
            cam.distance, cam.azimuth, cam.elevation = 1.6, 215, -25
            r.update_scene(self.data, cam)
        self._draw_perception(r.scene)
        img = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
        # text overlay: the same lines as the viewer
        texts = self._overlay(t, phase, note)
        font, fs, lh = cv2.FONT_HERSHEY_SIMPLEX, 0.5, 19
        left, right = texts[0][2].split("\n"), texts[0][3].split("\n")
        rows = max(len(left), len(right))
        box = img[6:14 + rows * lh, 6:640].copy()
        img[6:14 + rows * lh, 6:640] = (0.45 * box).astype(img.dtype)
        for i in range(rows):
            y = 22 + i * lh
            if i < len(left):
                cv2.putText(img, left[i], (12, y), font, fs, (200, 200, 200), 1, cv2.LINE_AA)
            if i < len(right):
                cv2.putText(img, right[i], (200, y), font, fs, (255, 255, 255), 1, cv2.LINE_AA)
        status, note2 = texts[1][2], texts[1][3]
        col = (90, 220, 90) if status == "SUCCESS" else ((80, 80, 255) if status.startswith("ENDED") else (255, 255, 255))
        cv2.putText(img, status, (12, img.shape[0] - 40), font, 0.9, col, 2, cv2.LINE_AA)
        if note2:
            cv2.putText(img, note2, (12, img.shape[0] - 14), font, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        rec["writer"].write(img)
        rec["frames"] += 1

    def render(self, t: float | None = None, phase: str | None = None, note: str | None = None):
        if self.render_mode == "record":
            self._record_frame(self.t if t is None else t, phase, note)
            return None
        if self.render_mode == "human":
            if self._viewer is None:
                import mujoco.viewer
                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
                if self.render_camera:     # look through a robot camera (keys [ and ] cycle cameras, Esc = free)
                    self._viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                    self._viewer.cam.fixedcamid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA,
                                                                    self.render_camera)
                else:
                    self._viewer.cam.lookat[:] = [0.6, 0.0, 0.35]
                    self._viewer.cam.distance = 1.6
                    self._viewer.cam.azimuth = 215
                    self._viewer.cam.elevation = -25
            t = self.t if t is None else t
            # real-time pacing (render_speed = 1: simulated seconds = wall-clock seconds)
            if self.render_speed > 0:
                now = time.time()
                if self._pace is None:
                    self._pace = (now, t)
                lag = (t - self._pace[1]) / self.render_speed - (now - self._pace[0])
                if lag > 0:
                    time.sleep(min(lag, 0.2))
                elif lag < -0.5:                         # slower than real time: do not try to catch up
                    self._pace = (now, t)
            try:
                self._viewer.set_texts(self._overlay(t, phase, note))
            except Exception:                            # older MuJoCo without text overlays
                pass
            self._draw_perception()
            self._viewer.sync()
            return None
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, 480, 640)
            if self.render_camera:
                self._renderer.update_scene(self.data, camera=self.render_camera)
            else:
                cam = mujoco.MjvCamera()
                cam.lookat[:] = [0.6, 0.0, 0.35]
                cam.distance, cam.azimuth, cam.elevation = 1.6, 215, -25
                self._renderer.update_scene(self.data, cam)
            self._renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
            return self._renderer.render()
        return None

    def _draw_perception(self, scn=None):
        """Markers in the viewer for what the controller perceives:"""
        if scn is None:
            try:
                scn = self._viewer.user_scn
            except Exception:
                return
            scn.ngeom = 0
        dets = getattr(self, "last_detections", {}).get("hull_camera", {})
        if not dets or self.estimator_name == "oracle_3d":
            return
        pb, rb = self.physics.base_pose()
        T_wb = make_T(rb, pb)
        colors = {"connector": (1.0, 0.45, 0.1, 1.0), "receptacle": (0.1, 0.85, 1.0, 1.0)}
        for obj, det in dets.items():
            T = self.estimates.get(obj)
            if T is None:
                continue
            pts = (T_wb @ T)[:3, :3] @ self.labeler.keypoints[obj].T
            pts = pts.T + (T_wb @ T)[:3, 3]
            for p_w, vis in zip(pts, det.keypoints_visible):
                if not vis or scn.ngeom >= scn.maxgeom:
                    continue
                mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.004, 0, 0]),
                                    p_w.astype(np.float64), np.eye(3).ravel(), np.array(colors[obj], np.float32))
                scn.ngeom += 1

    def _overlay(self, t, phase=None, note=None):
        """Text in the viewer: what is running, the outcome, and live stability signals."""
        F, Gp = mujoco.mjtFontScale, mujoco.mjtGridPos
        d = self.dist.info()
        en = d.get("enabled", [])
        dist = (", ".join(en) if len(en) <= 4 else f"{len(en)} plug-ins") if en else "none"
        sev = d.get("severity")
        if sev is not None:
            dist += f"   (severity s = {sev if not isinstance(sev, dict) else 'per plug-in'})"
        if phase is None:
            phase = getattr(getattr(self, "controller", None), "phase", "")
        st = self.stab
        e = np.linalg.norm(st.e[-1]) * 1000 if st.e else 0.0
        vp = np.linalg.norm(st.vpos[-1]) * 1000 if st.vpos else 0.0
        tilt = st.vatt[-1] if st.vatt else 0.0
        n = len(st.t)
        if n >= 10 and (n - self._overlay_cache[0] >= 25 or self._overlay_cache[1] is None):
            st._summary = None
            sm = st.summary()
            self._overlay_cache = (n, sm)
        sm = self._overlay_cache[1] if n >= 10 else None
        live = "-" if sm is None else (f"{sm['class'].upper()}  (arm {sm['class_arm']}, vehicle {sm['class_vehicle']})"
                                       + (f"\n{', '.join(sm['reasons'][:3])}" if sm["reasons"] else ""))
        osc = "-" if sm is None else f"{sm['osc_late_mm']:.2f} mm, growth {sm['growth_rate']:+.2f} /s"
        if self.terminal is None:
            status = "running"
        else:
            r, ok = self.terminal
            status = "SUCCESS" if ok else f"ENDED: {r}"
        dets = getattr(self, "last_detections", {}).get("hull_camera", {})
        seen = "  ".join(f"{o} {d.n_visible}/{len(d.keypoints_visible)} kp" for o, d in dets.items()) or "nothing detected"
        left = ("time\nphase\ndisturbances\nhull camera\nTCP tracking error\nTCP oscillation\nvehicle offset / tilt"
                "\nstability (live)")
        right = (f"{t:+.2f} s\n{phase}\n{dist}\n{seen}\n{e:.1f} mm\n{osc}\n{vp:.0f} mm / {tilt:.1f} deg\n{live}")
        texts = [(F.mjFONTSCALE_150, Gp.mjGRID_TOPLEFT, left, right)]
        texts.append((F.mjFONTSCALE_200, Gp.mjGRID_BOTTOMLEFT, status, note or self.render_note or ""))
        return texts

    def watch(self, seconds: float, action_fn=None):
        """After an episode has ended:"""
        if self.render_mode not in ("human", "record") or seconds == 0:
            return
        t_end = self.t
        reason = self.terminal[0] if self.terminal else "?"
        what = "until you close the window" if seconds < 0 else f"for {seconds:g} s more"
        self.render_note = f"episode over at t = {t_end:.2f} s ({reason}) - simulation continues {what}"
        obs = self._last_obs
        while self.viewer_running() and (seconds < 0 or self.t - t_end < seconds):
            if self._dead:                       # numerically diverged: nothing left to simulate
                self.render()
                time.sleep(0.05)
                self.t += 0.05
                continue
            a = np.zeros(self.action_space.shape) if action_fn is None else action_fn(obs)
            obs, *_ = self.step(a)
        self.render_note = None

    def viewer_running(self) -> bool:
        return self._viewer is None or self._viewer.is_running()

    def close(self):
        self.stop_recording()
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
