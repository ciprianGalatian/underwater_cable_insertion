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

"""Arm kinematics in the robot BASE frame (what a real robot knows from its encoders)."""
from __future__ import annotations

import math

import mujoco
import numpy as np

from .geometry import log_so3
from .physics import LabPhysics


class ArmKinematics:
    def __init__(self, physics: LabPhysics):
        self.p = physics
        self.m = physics.model
        self.d = mujoco.MjData(self.m)
        # UUV joints at 0 -> vehicle at its reference pose T0; results are converted into the base frame
        self.d.qpos[physics.base_qadr] = 0.0
        self.R0 = physics.base_R0.copy()
        self.p0 = physics.base_p0.copy()
        self.qadr, self.dadr = physics.arm_qadr, physics.arm_dadr
        self.lo = physics.arm_range[:, 0] + 0.03
        self.hi = physics.arm_range[:, 1] - 0.03
        self.tcp = physics.tcp_sid
        # bodies supported by the arm servos (links + gripper, NOT the grasped connector/cable)
        m = self.m
        self.support_bodies = [b for b in physics.arm_bodies if m.body_mass[b] > 0]
        self._jacp = np.zeros((3, m.nv))
        self._jacr = np.zeros((3, m.nv))
        cam = physics.cam_ids["wrist_camera"]
        self._wrist_cam = cam

    def _set(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def fk(self, q) -> tuple[np.ndarray, np.ndarray]:
        self._set(q)
        return (self.R0.T @ (self.d.site_xpos[self.tcp] - self.p0),
                self.R0.T @ self.d.site_xmat[self.tcp].reshape(3, 3))

    def _to_base(self, t_world: np.ndarray) -> np.ndarray:
        t0 = np.eye(4)
        t0[:3, :3], t0[:3, 3] = self.R0, self.p0
        return np.linalg.inv(t0) @ t_world

    def tcp_to_wrist_camera(self, q) -> np.ndarray:
        """Hand-eye calibration T_tcp_cam (constant; computed from the model)."""
        self._set(q)
        mujoco.mj_camlight(self.m, self.d)
        t_tcp = np.eye(4)
        t_tcp[:3, :3] = self.d.site_xmat[self.tcp].reshape(3, 3)
        t_tcp[:3, 3] = self.d.site_xpos[self.tcp]
        t_cam = np.eye(4)
        t_cam[:3, :3] = self.d.cam_xmat[self._wrist_cam].reshape(3, 3)
        t_cam[:3, 3] = self.d.cam_xpos[self._wrist_cam]
        return np.linalg.inv(t_tcp) @ t_cam

    def base_to_camera(self, name: str, q) -> np.ndarray:
        self._set(q)
        mujoco.mj_camlight(self.m, self.d)
        cid = self.p.cam_ids[name]
        t = np.eye(4)
        t[:3, :3] = self.d.cam_xmat[cid].reshape(3, 3)
        t[:3, 3] = self.d.cam_xpos[cid]
        return self._to_base(t)

    def jacobian(self, q) -> np.ndarray:
        self._set(q)
        mujoco.mj_jacSite(self.m, self.d, self._jacp, self._jacr, self.tcp)
        return np.vstack([self.R0.T @ self._jacp[:, self.dadr], self.R0.T @ self._jacr[:, self.dadr]])

    def ik(self, p_des, r_des, q_seed, posture=None, iters: int = 60, tol_p: float = 1e-4,
           tol_r: float = 1e-3, damping: float = 0.02, step_limit: float = 0.25, null_gain: float = 0.05):
        """Damped least squares IK with joint limits and a null-space posture bias."""
        q = np.clip(np.array(q_seed, float), self.lo, self.hi)
        posture = q.copy() if posture is None else posture
        ep = er = None
        for _ in range(iters):
            p, r = self.fk(q)
            ep = p_des - p
            er = log_so3(r_des @ r.T)
            if np.linalg.norm(ep) < tol_p and np.linalg.norm(er) < tol_r:
                break
            mujoco.mj_jacSite(self.m, self.d, self._jacp, self._jacr, self.tcp)
            j = np.vstack([self.R0.T @ self._jacp[:, self.dadr], self.R0.T @ self._jacr[:, self.dadr]])
            jjt = j @ j.T + damping ** 2 * np.eye(6)
            jpinv = j.T @ np.linalg.inv(jjt)
            dq = jpinv @ np.concatenate([ep, er])
            dq += (np.eye(7) - jpinv @ j) @ (null_gain * (posture - q))
            n = np.max(np.abs(dq))
            if n > step_limit:
                dq *= step_limit / n
            q = np.clip(q + dq, self.lo, self.hi)
        ok = np.linalg.norm(ep) < 2e-3 and np.linalg.norm(er) < math.radians(1.0)
        return q, bool(ok), float(np.linalg.norm(ep)), float(np.linalg.norm(er))

    def manipulability(self, q) -> float:
        s = np.linalg.svd(self.jacobian(q), compute_uv=False)
        return float(s[-1])

    def gravity_torque(self, q, gravity_base: np.ndarray, net_mass: np.ndarray) -> np.ndarray:
        """Joint torques the servos must supply to hold the arm+gripper static."""
        self._set(q)
        tau = np.zeros(7)
        g_world = self.R0 @ gravity_base
        for b in self.support_bodies:
            mujoco.mj_jacBodyCom(self.m, self.d, self._jacp, None, b)
            tau -= self._jacp[:, self.dadr].T @ (net_mass[b] * g_world)
        return tau
