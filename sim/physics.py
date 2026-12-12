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

"""MuJoCo model wrapper shared by the environment, the editor and the validation tools."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .config import MODEL_DIR
from .geometry import mat_to_rpy_deg, quat_to_mat

ARM_JOINTS = [f"right_j{i}" for i in range(7)]
ARM_ACTUATORS = [f"a{i}" for i in range(7)]
MENAGERIE_HOME = np.array([0.0, -1.18, 0.0, 2.18, 0.0, 0.57, 3.3161])


def geom_volume(model: mujoco.MjModel, g: int) -> float:
    t, s = int(model.geom_type[g]), model.geom_size[g]
    G = mujoco.mjtGeom
    if t == G.mjGEOM_BOX:
        return 8.0 * s[0] * s[1] * s[2]
    if t == G.mjGEOM_SPHERE:
        return 4.0 / 3.0 * math.pi * s[0] ** 3
    if t == G.mjGEOM_CAPSULE:
        return math.pi * s[0] ** 2 * 2.0 * s[1] + 4.0 / 3.0 * math.pi * s[0] ** 3
    if t == G.mjGEOM_CYLINDER:
        return math.pi * s[0] ** 2 * 2.0 * s[1]
    if t == G.mjGEOM_ELLIPSOID:
        return 4.0 / 3.0 * math.pi * s[0] * s[1] * s[2]
    return 0.0


@dataclass
class ContactSummary:
    max_penetration: float          # [m] deepest contact (positive = penetration)
    pad_left: bool
    pad_right: bool
    connector_socket_force: float   # [N]
    robot_env_contact: list         # names of env geoms touched by arm/gripper (not pads/connector)
    connector_env_contact: bool
    robot_env_force: float = 0.0    # [N] total normal force of those arm/gripper-environment contacts


class LabPhysics:
    def __init__(self, model_dir: str | Path = MODEL_DIR):
        model_dir = Path(model_dir)
        self.meta = json.loads((model_dir / "scene_meta.json").read_text(encoding="utf-8"))
        self.model = mujoco.MjModel.from_xml_path(str(model_dir / "scene.xml"))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.nominal = {
            "density": float(m.opt.density), "viscosity": float(m.opt.viscosity),
            "wind": m.opt.wind.copy(), "dof_damping": m.dof_damping.copy(),
            "actuator_gainprm": m.actuator_gainprm.copy(), "actuator_biasprm": m.actuator_biasprm.copy(),
            "geom_friction": m.geom_friction.copy(),
        }
        self._cache_ids()
        # physical (dry) mass / inertia; run-time body_mass = physical + hydrodynamic added mass
        self.m_phys = m.body_mass.copy()
        self.inertia_phys = m.body_inertia.copy()
        self.inertia_phys_nominal = m.body_inertia.copy()
        self.m_phys_nominal = self.m_phys.copy()
        self.added_mass = np.zeros(m.nbody)
        self.rho0 = float(m.opt.density)          # design (trim) density of the water
        self._compute_buoyancy_terms()
        self.volume_nominal = self.body_volume.copy()
        self.local_density: np.ndarray | None = None   # per-body water density (stratification), else uniform
        self.set_water(self.nominal["density"], self.nominal["viscosity"], self.nominal["wind"])

    # ids
    def _id(self, kind, name):
        i = mujoco.mj_name2id(self.model, kind, name)
        if i < 0:
            raise KeyError(f"{name} not found in model; rebuild the scene (python editor.py, Save)")
        return i

    def _cache_ids(self):
        m, O = self.model, mujoco.mjtObj
        self.arm_jids = [self._id(O.mjOBJ_JOINT, n) for n in ARM_JOINTS]
        self.arm_qadr = np.array([m.jnt_qposadr[j] for j in self.arm_jids])
        self.arm_dadr = np.array([m.jnt_dofadr[j] for j in self.arm_jids])
        self.arm_aids = np.array([self._id(O.mjOBJ_ACTUATOR, n) for n in ARM_ACTUATORS])
        self.arm_kp = m.actuator_gainprm[self.arm_aids, 0].copy()      # nominal servo gains (controller's knowledge)
        self.arm_kv = -m.actuator_biasprm[self.arm_aids, 2].copy()
        self.arm_range = m.jnt_range[self.arm_jids].copy()
        self.grip_aid = self._id(O.mjOBJ_ACTUATOR, "gripper")
        self.finger_jids = [self._id(O.mjOBJ_JOINT, f"finger_{s}_joint") for s in ("left", "right")]
        self.finger_qadr = np.array([m.jnt_qposadr[j] for j in self.finger_jids])
        self.tcp_sid = self._id(O.mjOBJ_SITE, "tcp")
        self.base_bid = self._id(O.mjOBJ_BODY, "base")
        self.base_target_bid = self._id(O.mjOBJ_BODY, "uuv_target")
        self.base_mid = int(m.body_mocapid[self.base_target_bid])      # station-keeping set-point
        self.base_jids = [self._id(O.mjOBJ_JOINT, n) for n in
                          ("uuv_surge", "uuv_sway", "uuv_heave", "uuv_yaw", "uuv_pitch", "uuv_roll")]
        self.base_qadr = np.array([m.jnt_qposadr[j] for j in self.base_jids])
        self.base_dadr = np.array([m.jnt_dofadr[j] for j in self.base_jids])
        self.base_p0 = m.body_pos[self.base_bid].copy()                   # reference pose (all joints 0)
        self.base_R0 = quat_to_mat(m.body_quat[self.base_bid])
        self.base_hinge_c = m.jnt_pos[self.base_jids[3]].copy()           # hinges act about the vehicle CoM
        self.gripper_bid = self._id(O.mjOBJ_BODY, "gripper")
        self.connector_bid = mujoco.mj_name2id(m, O.mjOBJ_BODY, "connector")
        self.tray_bid = self._id(O.mjOBJ_BODY, "tray")
        self.receptacle_bid = self._id(O.mjOBJ_BODY, "receptacle")
        self.force_sid = self._id(O.mjOBJ_SENSOR, "wrist_force")
        self.torque_sid = self._id(O.mjOBJ_SENSOR, "wrist_torque")
        self.force_adr = int(m.sensor_adr[self.force_sid])
        self.torque_adr = int(m.sensor_adr[self.torque_sid])
        self.cam_ids = {n: self._id(O.mjOBJ_CAMERA, n) for n in ("hull_camera", "wrist_camera")}
        self.pad_gids = {self._id(O.mjOBJ_GEOM, "finger_left_pad"), self._id(O.mjOBJ_GEOM, "finger_right_pad")}
        self.pad_left_gid = self._id(O.mjOBJ_GEOM, "finger_left_pad")
        self.pad_right_gid = self._id(O.mjOBJ_GEOM, "finger_right_pad")

        # Geom classification by owning body subtree
        def subtree(b0):
            out = set()
            for b in range(m.nbody):
                x = b
                while x > 0:
                    if x == b0:
                        out.add(b)
                        break
                    x = int(m.body_parentid[x])
            return out
        robot_bodies = subtree(self._id(O.mjOBJ_BODY, "right_l0"))
        self.robot_gids = {g for g in range(m.ngeom) if m.geom_bodyid[g] in robot_bodies and m.geom_contype[g]}
        self.connector_gids = {g for g in range(m.ngeom) if self.connector_bid >= 0 and m.geom_bodyid[g] == self.connector_bid}
        self.socket_gids = {g for g in range(m.ngeom) if m.geom_bodyid[g] == self.receptacle_bid}
        self.env_gids = {g for g in range(m.ngeom) if m.geom_contype[g] == 2}
        self.cable_gids = {}
        for c in self.meta["cables"]:
            bids = {self._id(O.mjOBJ_BODY, b) for b in c["bodies"]}
            self.cable_gids[c["name"]] = {g for g in range(m.ngeom) if m.geom_bodyid[g] in bids}
        self.arm_bodies = sorted(robot_bodies)

    def _compute_buoyancy_terms(self):
        m = self.model
        vol = np.zeros(m.nbody)
        for g in range(m.ngeom):
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                continue
            b = int(m.geom_bodyid[g])
            if b == 0 or m.body_mocapid[b] >= 0:
                continue
            vol[b] += geom_volume(m, g)
        # Bodies rigidly attached (no own joint) still move: include every non-static body.
        movable = np.array([m.body_dofnum[m.body_weldid[b]] > 0 for b in range(m.nbody)])
        vol = np.where(movable, vol, 0.0)
        # Arm links: displaced volume chosen so buoyancy = ratio * weight at the nominal density.
        ratio = float(self.meta["config"]["robot"].get("arm_buoyancy_ratio", 0.9))
        rho0 = max(self.rho0, 1e-9)
        for b in range(m.nbody):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if name.startswith("right_l") or name == "head":
                vol[b] = ratio * self.m_phys[b] / rho0 if self.rho0 > 0 else 0.0
        # The vehicle is ballasted neutrally buoyant at the design density TOGETHER WITH its manipulator
        # (the arm's own net weight in water is carried by the vehicle's foam / ballast, not the thrusters).
        arm_net = sum(self.m_phys[b] - self.rho0 * vol[b] for b in self.arm_bodies)
        vol[self.base_bid] = (self.m_phys[self.base_bid] + arm_net) / rho0 if self.rho0 > 0 else 0.0
        self.body_volume = vol

    # water / randomization
    def set_water(self, density: float, viscosity: float | None = None, current=None):
        m = self.model
        m.opt.density = float(density)
        if viscosity is not None:
            m.opt.viscosity = float(viscosity)
        if current is not None:
            m.opt.wind[:] = np.asarray(current, float)
        self.update_gravcomp()

    def update_gravcomp(self):
        """Buoyancy as gravity compensation:"""
        m = self.model
        rho = self.local_density if self.local_density is not None else float(m.opt.density)
        m_tot = np.maximum(m.body_mass, 1e-12)
        gc = 1.0 - (self.m_phys - rho * self.body_volume) / m_tot
        m.body_gravcomp[:] = np.where(self.m_phys > 0, gc, 0.0)
        if m.opt.density <= 0 and self.local_density is None:   # water switched off: nothing floats,
            m.body_gravcomp[self.base_bid] = 1.0                 # the vehicle is still held up (hovering)

    def set_added_mass(self, added: np.ndarray):
        """Isotropic hydrodynamic added mass per body (rotational inertia scaled in proportion)."""
        m = self.model
        self.added_mass = np.asarray(added, float).copy()
        ratio = np.where(self.m_phys > 0, (self.m_phys + self.added_mass) / np.maximum(self.m_phys, 1e-12), 1.0)
        m.body_mass[:] = self.m_phys + self.added_mass
        m.body_inertia[:] = self.inertia_phys * ratio[:, None]
        self.update_gravcomp()

    def set_physical_mass(self, bids, masses):
        """Change the dry mass of bodies (e.g. a denser cable); keeps added mass and buoyancy consistent."""
        for b, mm in zip(bids, masses):
            r = mm / max(self.m_phys[b], 1e-12)
            self.m_phys[b] = mm
            self.inertia_phys[b] *= r
        self.set_added_mass(self.added_mass)

    def reset_mass_model(self):
        self.m_phys = self.m_phys_nominal.copy()
        self.inertia_phys = self.inertia_phys_nominal.copy()
        self.body_volume = self.volume_nominal.copy()
        self.local_density = None
        self.set_added_mass(np.zeros(self.model.nbody))

    def net_mass(self, density: float) -> np.ndarray:
        """Weight minus buoyancy, in kg, per body (what the arm servos must carry)."""
        return self.m_phys - density * self.body_volume

    def gravcomp_for_density(self, density: float) -> np.ndarray:   # kept for backwards compatibility
        return 1.0 - self.net_mass(density) / np.maximum(self.model.body_mass, 1e-12)

    # numerical health
    def instability_count(self) -> int:
        """MuJoCo's own count of bad steps (NaN / Inf / huge qpos, qvel or qacc)."""
        w = self.data.warning
        W = mujoco.mjtWarning
        return int(w[W.mjWARN_BADQPOS].number + w[W.mjWARN_BADQVEL].number + w[W.mjWARN_BADQACC].number)

    # state
    def get_state(self) -> dict:
        d = self.data
        return {k: getattr(d, k).copy() for k in
                ("qpos", "qvel", "act", "ctrl", "mocap_pos", "mocap_quat", "qacc_warmstart", "plugin_state")} | {
            "time": float(d.time)}

    def set_state(self, s: dict):
        d = self.data
        for k, v in s.items():
            if k == "time":
                d.time = v
            else:
                getattr(d, k)[:] = v
        d.qfrc_applied[:] = 0
        d.xfrc_applied[:] = 0
        mujoco.mj_forward(self.model, self.data)

    # actuation
    def arm_q(self) -> np.ndarray:
        return self.data.qpos[self.arm_qadr].copy()

    def arm_qd(self) -> np.ndarray:
        return self.data.qvel[self.arm_dadr].copy()

    def set_arm_command(self, q_des: np.ndarray, tau_ff: np.ndarray | None = None, qd_des: np.ndarray | None = None):
        """Servo law:"""
        q = np.clip(q_des, self.arm_range[:, 0], self.arm_range[:, 1])
        ctrl = q.copy()
        if tau_ff is not None:
            ctrl += tau_ff / self.arm_kp
        if qd_des is not None:
            ctrl += self.arm_kv / self.arm_kp * qd_des
        self.data.ctrl[self.arm_aids] = ctrl

    def set_gripper(self, close: bool, dt: float | None = None, speed: float = 0.06):
        """Close:"""
        target = -0.03 if close else self.meta["robot"]["finger_open_q"]
        cur = float(self.data.ctrl[self.grip_aid])
        if dt is None:
            self.data.ctrl[self.grip_aid] = target
        else:
            step = speed * dt
            self.data.ctrl[self.grip_aid] = cur + float(np.clip(target - cur, -step, step))

    def finger_q(self) -> np.ndarray:
        return self.data.qpos[self.finger_qadr].copy()

    def gripper_opening(self) -> float:
        return float(self.meta["robot"]["pad_gap_at_zero"] + np.sum(self.finger_q()))

    def wrist_wrench(self) -> np.ndarray:
        d = self.data
        return np.concatenate([d.sensordata[self.force_adr:self.force_adr + 3],
                               d.sensordata[self.torque_adr:self.torque_adr + 3]]).copy()

    def set_arm_qpos(self, q: np.ndarray):
        self.data.qpos[self.arm_qadr] = q
        self.data.qvel[self.arm_dadr] = 0
        self.set_arm_command(q)

    # poses
    def body_pose(self, bid: int) -> tuple[np.ndarray, np.ndarray]:
        return self.data.xpos[bid].copy(), self.data.xmat[bid].reshape(3, 3).copy()

    def site_pose(self, sid: int) -> tuple[np.ndarray, np.ndarray]:
        return self.data.site_xpos[sid].copy(), self.data.site_xmat[sid].reshape(3, 3).copy()

    def base_pose(self):
        return self.body_pose(self.base_bid)

    def set_base_pose(self, pos, quat, teleport: bool = False):
        """Move the UUV station-keeping set-point. teleport=True also places the vehicle there at rest."""
        self.data.mocap_pos[self.base_mid] = pos
        self.data.mocap_quat[self.base_mid] = quat
        if teleport:
            self.data.qpos[self.base_qadr] = self.base_joint_coords(pos, quat_to_mat(quat))
            self.data.qvel[self.base_dadr] = 0.0

    def base_joint_coords(self, pos, rot) -> np.ndarray:
        """Joint values (surge, sway, heave, yaw, pitch, roll) that put the vehicle frame at (pos, rot)."""
        R = self.base_R0.T @ rot
        roll, pitch, yaw = np.radians(mat_to_rpy_deg(R))
        c = self.base_hinge_c
        s = self.base_R0.T @ (np.asarray(pos, float) - self.base_p0) - c + R @ c
        return np.array([s[0], s[1], s[2], yaw, pitch, roll])

    def camera_pose(self, name: str):
        cid = self.cam_ids[name]
        return self.data.cam_xpos[cid].copy(), self.data.cam_xmat[cid].reshape(3, 3).copy()

    # contacts
    def contact_summary(self) -> ContactSummary:
        m, d = self.model, self.data
        pen = 0.0
        left = right = False
        sock = 0.0
        robot_env = []
        robot_f = 0.0
        conn_env = False
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if c.exclude:
                continue
            pen = max(pen, -float(c.dist))
            pair = (g1, g2)
            if self.connector_gids & set(pair):
                other = g2 if g1 in self.connector_gids else g1
                if other == self.pad_left_gid:
                    left = True
                elif other == self.pad_right_gid:
                    right = True
                elif other in self.socket_gids:
                    mujoco.mj_contactForce(m, d, i, f6)
                    sock += float(np.linalg.norm(f6[:3]))
                elif other in self.env_gids:
                    conn_env = True
            if (g1 in self.robot_gids and g2 in self.env_gids) or (g2 in self.robot_gids and g1 in self.env_gids):
                e = g2 if g1 in self.robot_gids else g1
                robot_env.append(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, e))
                mujoco.mj_contactForce(m, d, i, f6)
                robot_f += abs(float(f6[0]))
        return ContactSummary(pen, left, right, sock, robot_env, conn_env, robot_f)

    def max_penetration(self) -> tuple[float, str]:
        m, d = self.model, self.data
        worst, label = 0.0, ""
        for i in range(d.ncon):
            c = d.contact[i]
            if c.exclude:
                continue
            if -c.dist > worst:
                worst = -float(c.dist)
                label = (f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom1))} / "
                         f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2))}")
        return worst, label

    def step(self, n: int = 1):
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
