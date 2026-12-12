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

"""Scene checks: physics sanity, task feasibility, cable model vs beam theory, disturbance physics."""
from __future__ import annotations

import copy
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import mujoco
import numpy as np

from .controller import ClassicalController
from .disturbances import G, load_disturbance_config
from .geometry import inv_T, make_T
from .physics import LabPhysics
from .scene import _add_cable, _sub


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    warn_only: bool = False

    def line(self) -> str:
        tag = "PASS" if self.ok else ("WARN" if self.warn_only else "FAIL")
        return f"[{tag}] {self.name}: {self.detail}"


def reach_envelope(env, shift: float = 0.05, yaw_deg: float = 6.0, n_dir: int = 8):
    """Is the task still reachable when the vehicle sits off its nominal pose (station-keeping offset of the
    randomisation plus drift from the disturbances)? Tries n_dir horizontal directions at `shift` metres,
    each with +-yaw_deg, and follows grasp -> pre-insert -> seated with short IK steps from the ready pose,
    like the controller does. Returns (worst min singular value, worst joint-limit margin in rad, failures)."""
    p, kin, meta = env.physics, env.kin, env.meta
    ctrl = ClassicalController(kin, meta, env.task.get("controller"), env.nom_net_mass)
    base_p, base_r = p.base_pose()
    T_bw = inv_T(make_T(base_r, base_p))
    pc, rc = p.body_pose(p.connector_bid)
    pr, rr = p.body_pose(p.receptacle_bid)
    T_conn0, T_rec0 = T_bw @ make_T(rc, pc), T_bw @ make_T(rr, pr)
    worst_sv, worst_lim, fails = 1.0, 1.0, []
    for k in range(n_dir):
        a = 2 * math.pi * k / n_dir
        for yaw in (-yaw_deg, yaw_deg):
            y = math.radians(yaw)
            R = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
            T_off = inv_T(make_T(R, np.array([shift * math.cos(a), shift * math.sin(a), 0.0])))
            T_conn, T_rec = T_off @ T_conn0, T_off @ T_rec0
            ctrl = ClassicalController(kin, meta, env.task.get("controller"), env.nom_net_mass)
            ctrl.R_pref = kin.fk(env.ready_q)[1]
            grasp = ctrl.grasp_tcp_pose(T_conn)
            ctrl.T_tcp_conn = inv_T(ctrl.T_conn_tcp)
            pre = grasp.copy()
            pre[:3, 3] += np.array([0, 0, 1.0]) * ctrl.cfg["pregrasp_height"]
            travel = ctrl.cfg["standoff"] + ctrl.funnel_depth + ctrl.rec_depth - ctrl.cfg["insert_depth_margin"]
            path = [pre, grasp, pre, ctrl.preinsert_tcp_pose(T_rec), ctrl.preinsert_tcp_pose(T_rec, extra_x=travel)]
            q = env.ready_q.copy()
            p_now, r_now = kin.fk(q)
            for T in path:                     # straight-line steps of 1 cm, a few IK iterations each
                n = max(1, int(np.linalg.norm(T[:3, 3] - p_now) / 0.01))
                for i in range(1, n + 1):
                    q, ok, ep, er = kin.ik(p_now + (T[:3, 3] - p_now) * i / n, T[:3, :3], q,
                                           posture=env.ready_q, iters=8)
                q, ok, ep, er = kin.ik(T[:3, 3], T[:3, :3], q, posture=env.ready_q, iters=60)
                p_now = T[:3, 3]
                sv = kin.manipulability(q)
                lim = float(np.min(np.minimum(q - p.arm_range[:, 0], p.arm_range[:, 1] - q)))
                worst_sv, worst_lim = min(worst_sv, sv), min(worst_lim, lim)
                if not ok or sv < 0.05 or lim < 0.05:
                    fails.append((round(math.degrees(a)), yaw))
                    break
    return worst_sv, worst_lim, fails


def static_checks(env) -> list[Check]:
    """Checks that need no simulation: reachability, cable slack, camera coverage."""
    out: list[Check] = []
    p, kin, meta = env.physics, env.kin, env.meta
    ctrl = ClassicalController(kin, meta, env.task.get("controller"), env.nom_net_mass)
    base_p, base_r = p.base_pose()
    T_wb = make_T(base_r, base_p)
    T_bw = inv_T(T_wb)
    pc, rc = p.body_pose(p.connector_bid)
    pr, rr = p.body_pose(p.receptacle_bid)
    T_conn = T_bw @ make_T(rc, pc)
    T_rec = T_bw @ make_T(rr, pr)
    ctrl.R_pref = kin.fk(env.ready_q)[1]
    poses = {"grasp": ctrl.grasp_tcp_pose(T_conn)}        # also chooses the grasp variant (see controller)
    ctrl.T_tcp_conn = inv_T(ctrl.T_conn_tcp)
    pre = poses["grasp"].copy()
    pre[:3, 3] += np.array([0, 0, 1.0]) * ctrl.cfg["pregrasp_height"]
    poses["pregrasp"] = pre
    poses["pre-insert"] = ctrl.preinsert_tcp_pose(T_rec)
    travel = ctrl.cfg["standoff"] + ctrl.funnel_depth + ctrl.rec_depth - ctrl.cfg["insert_depth_margin"]
    poses["seated"] = ctrl.preinsert_tcp_pose(T_rec, extra_x=travel)
    q = env.ready_q.copy()
    for name, T in poses.items():
        q2, ok, ep, er = kin.ik(T[:3, 3], T[:3, :3], q, posture=env.ready_q, iters=300)
        lim = float(np.min(np.minimum(q2 - p.arm_range[:, 0], p.arm_range[:, 1] - q2)))
        sv = kin.manipulability(q2)
        good = ok and lim > 0.05 and sv > 0.05
        out.append(Check(f"reach {name}", good,
                         f"IK err {ep*1000:.2f} mm / {math.degrees(er):.2f} deg, joint-limit margin "
                         f"{math.degrees(lim):.1f} deg, min singular value {sv:.3f}"))
        q = q2
    # cable slack: distance anchor -> connector boot at the seated pose vs. cable length
    tgt = next((c for c in meta["cables"] if c["name"] == meta["target_cable"]), None)
    if tgt is not None and tgt["anchor_fixed"]:
        anchor = np.array(meta["config"]["cables"][[c["name"] for c in meta["config"]["cables"]].index(tgt["name"])]["anchor"]["pos"])
        T_seat_conn_w = T_wb @ poses["seated"] @ ctrl.T_tcp_conn
        boot = T_seat_conn_w[:3, :3] @ np.array([meta["connector"]["boot_end_x"], 0, 0]) + T_seat_conn_w[:3, 3]
        dist = float(np.linalg.norm(boot - anchor))
        ratio = dist / tgt["length"]
        out.append(Check("target cable slack", ratio < 0.9,
                         f"anchor->connector at insertion {dist:.3f} m vs cable length {tgt['length']:.3f} m "
                         f"({ratio*100:.0f}% taut; must stay < 90%)"))
    # cameras
    labels = env.labeler.label("hull_camera", objects=("connector", "receptacle"))
    for obj in ("connector", "receptacle"):
        lab = labels.objects[obj]
        out.append(Check(f"hull camera sees {obj}", lab.visible_fraction >= 0.4,
                         f"{lab.visible_fraction*100:.0f}% of keypoints visible, {lab.in_image.mean()*100:.0f}% inside image",
                         warn_only=True))
    # the receptacle ENTRANCE must face the hull camera: >= 2 of the 4 mouth corners (one full edge) visible and the mouth
    # normal (-x of the receptacle frame) within 60 deg of the direction to the camera
    rec = labels.objects["receptacle"]
    kp = env.labeler.keypoints["receptacle"]
    mouth = np.abs(kp[:, 0]) < 1e-6
    cam_pos = env.physics.camera_pose("hull_camera")[0]
    v = cam_pos - pr
    cos = float(-rr[:, 0] @ v / np.linalg.norm(v))
    n_vis = int(rec.keypoints_visible[mouth].sum())
    out.append(Check("hull camera sees receptacle entrance", n_vis >= 2 and cos >= 0.5,
                     f"{n_vis}/{int(mouth.sum())} mouth corners visible, entrance turned {math.degrees(math.acos(max(-1, min(1, cos)))):.0f} deg "
                     f"from the camera (max 60)"))
    # clearances
    g = meta["config"]["robot"]["gripper"]
    width = meta["connector"]["width"]
    out.append(Check("gripper opening vs connector", g["max_opening"] - width >= 0.02,
                     f"max opening {g['max_opening']*1000:.0f} mm, connector width {width*1000:.0f} mm "
                     f"(needs >= 20 mm total clearance)"))
    nose_beyond = meta["connector"]["tip_x"] - meta["robot"]["pad_half"][0]
    depth = meta["receptacle"]["depth"] - ctrl.cfg["insert_depth_margin"]
    out.append(Check("fingers stay outside receptacle", nose_beyond - depth - meta["receptacle"]["funnel_depth"] > 0.01,
                     f"nose sticks out {nose_beyond*1000:.0f} mm beyond the pads; seated depth "
                     f"{(depth + meta['receptacle']['funnel_depth'])*1000:.0f} mm incl. funnel"))
    return out


def physics_checks(env) -> list[Check]:
    """Settling: no initial penetration, connector stays in its cradle, cables come to rest."""
    out: list[Check] = []
    p = env.physics
    m, d = p.model, p.data
    mujoco.mj_resetData(m, d)
    p.set_arm_qpos(env.ready_q)
    d.qpos[p.finger_qadr] = env.meta["robot"]["finger_open_q"]
    mujoco.mj_forward(m, d)
    pen0, where0 = p.max_penetration()
    out.append(Check("initial penetration", pen0 < 0.001, f"{pen0*1000:.3f} mm ({where0 or 'no contacts'})"))
    cs = p.contact_summary()
    out.append(Check("robot free at ready pose", not cs.robot_env_contact, f"contacts: {cs.robot_env_contact or 'none'}"))
    c0 = d.xpos[p.connector_bid].copy()
    env._settled_state = None
    env._settle()
    p.set_state(env._settled_state)
    c1 = d.xpos[p.connector_bid].copy()
    disp = float(np.linalg.norm(c1 - c0))
    out.append(Check("connector rests in tray", disp < 0.004, f"moved {disp*1000:.2f} mm while settling"))
    out.append(Check("penetration after settling", env.settle_report["max_penetration"] < 0.001,
                     f"{env.settle_report['max_penetration']*1000:.3f} mm ({env.settle_report['where']})"))
    # residual motion of every cable after settling (+0.5 s more)
    for _ in range(250):
        mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)
    v6 = np.zeros(6)

    def seg_speed(name):
        # linear velocity of the segment's own centre of mass (cvel is expressed at the subtree centre of
        # mass of the whole cable, where a tiny rotation would look like a large speed)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name), v6, 0)
        return float(np.linalg.norm(v6[3:]))
    for c in env.meta["cables"]:
        speeds = [seg_speed(b) for b in c["bodies"]]
        vmax = float(np.max(speeds))
        out.append(Check(f"cable {c['name']} at rest", vmax < 0.01, f"max segment speed {vmax*1000:.1f} mm/s",
                         warn_only=True))
    return out


def beam_check() -> Check:
    try:
        sim, theory = cantilever_deflection(1e9, 0.006, 0.5, 1600.0, 0.05, settle=12.0)
    except FloatingPointError as e:
        return Check("cable model vs Euler-Bernoulli cantilever", False, str(e))
    err = (sim - theory) / theory
    return Check("cable model vs Euler-Bernoulli cantilever", abs(err) < 0.02,
                 f"tip deflection {sim*1000:.2f} mm vs theory {theory*1000:.2f} mm ({err*100:+.1f}%)")


# cable model vs beam theory
def cantilever_deflection(E: float, radius: float, length: float, density: float, seg_len: float,
                          dt: float = 0.002, settle: float = 6.0) -> tuple[float, float]:
    cfg = {"tray": {"pos": [0, 0, 0], "rpy": [0, 0, 0]}}
    cable = {"name": "beam", "anchor": {"type": "fixed", "pos": [0, 0, 1.0], "direction": [1, 0, 0]},
             "path": [], "end": [length, 0, 1.0], "radius": radius, "density": density,
             "youngs_modulus": E, "shear_modulus": E / 3.0, "damping": 0.0, "segment_length": seg_len,
             "friction": 0.5, "color": [1, 1, 0, 1]}
    root = ET.Element("mujoco")
    _sub(root, "option", timestep=f"{dt}", integrator="Euler")
    ext = _sub(_sub(root, "extension"), "plugin", plugin="mujoco.elasticity.cable")
    world = _sub(root, "worldbody")
    # the anchor auto-tangent point (4 cm) is collinear with a straight path, so the cable is straight
    info = _add_cable(world, ext, cfg, cable, {}, dt)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.body_gravcomp[:] = 0.0   # in air: no buoyancy (the builder adds a placeholder for water)
    data = mujoco.MjData(model)
    last = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, info["bodies"][-1])
    seg = np.linalg.norm(np.diff(np.array(info["nodes"]), axis=0), axis=1)[-1]
    for k in range(int(settle / dt)):
        mujoco.mj_step(model, data)
        if not np.all(np.isfinite(data.qpos)) or data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0:
            raise FloatingPointError(
                f"cantilever (E={E:.0e}, seg={seg_len*100:.1f} cm) diverged at t={k*dt:.3f} s on MuJoCo "
                f"{mujoco.__version__}; please send this message and MUJOCO_LOG.TXT")
    tip = data.xpos[last] + data.xmat[last].reshape(3, 3)[:, 0] * seg
    sim = 1.0 - tip[2]   # info["length"] = free length from the clamp face (anchor.pos) to the tip
    w = density * math.pi * radius ** 2 * 9.81
    ei = E * math.pi * radius ** 4 / 4.0
    theory = w * info["length"] ** 4 / (8.0 * ei)
    return sim, theory


# disturbance physics vs analytic results
def _env_with(plugins: dict, overrides: dict, pre_roll: float = 0.0):
    from .env import CableInsertionEnv
    cfg = copy.deepcopy(load_disturbance_config())
    cfg["pre_roll"] = pre_roll
    cfg["vehicle_envelope"] = None      # analytic references test the physics itself, not the operating limits
    for name, prm in overrides.items():
        cfg["plugins"][name]["nominal"] = {**cfg["plugins"][name]["nominal"], **prm}
    env = CableInsertionEnv(disturbances={n: True for n in plugins}, disturbance_config=cfg)
    # analytic references assume still water: ignore any current set in the scene (water.current)
    env.nom_current[:] = 0.0
    env.physics.nominal["wind"] = np.zeros(3)
    env.physics.set_water(env.nom_density, None, np.zeros(3))
    env.reset(seed=0)
    return env


def _hold(env, seconds: float, record=None):
    """Arm holds the ready pose, disturbances run; record(t) called every control step."""
    p = env.physics
    g = env.model.opt.gravity
    n = int(round(seconds / env.dt))
    bad0 = p.instability_count()
    for k in range(n):
        t = k * env.dt
        _, R = p.base_pose()
        p.set_arm_command(env.ready_q, env.kin.gravity_torque(p.arm_q(), R.T @ g, env.nom_net_mass))
        env.dist.control(t, env.dt)
        for i in range(env.n_sub):
            env.dist.substep(t + i * env.dt_phys, env.dt_phys)
            mujoco.mj_step(env.model, env.data)
        if p.instability_count() != bad0:      # MuJoCo reset the state after a NaN step: stop, do not loop
            raise FloatingPointError(f"simulation diverged at t = {t:.3f} s of the check")
        if record:
            record(t + env.dt)


def check_wave_following() -> tuple[bool, str]:
    """A neutrally buoyant vehicle with (almost) no station keeping must follow the water particles:"""
    H, T, depth = 1.0, 6.0, 10.0
    env = _env_with(["orbital_waves", "base_coupling"],
                    {"orbital_waves": {"height": H, "period": T, "depth": depth, "components": 1,
                                       "direction_deg": 0.0, "direction_spread_deg": 0.0},
                     "base_coupling": {"sk_bandwidth": 0.02, "sk_integral": 0.0}})
    p = env.physics
    xs, zs = [], []
    _hold(env, 4 * T, lambda t: (xs.append(p.data.xipos[p.base_bid, 0]), zs.append(p.data.xipos[p.base_bid, 2]))
          if t > T else None)
    k = (2 * math.pi / T) ** 2 / G
    theory = H / 2 * math.exp(-k * depth)
    # A body released at rest in moving water keeps a slowly decaying drift on top of the orbit:
    # fit offset + drift + oscillation at the wave frequency and compare the oscillation amplitude.
    t = T + env.dt * np.arange(1, len(xs) + 1)
    w = 2 * math.pi / T
    A = np.stack([np.ones_like(t), t, t * t, np.cos(w * t), np.sin(w * t)], axis=1)
    ax = float(np.hypot(*np.linalg.lstsq(A, np.array(xs), rcond=None)[0][3:]))
    az = float(np.hypot(*np.linalg.lstsq(A, np.array(zs), rcond=None)[0][3:]))
    ok = abs(ax - theory) / theory < 0.12 and abs(az - theory) / theory < 0.12
    return ok, (f"vehicle orbit {ax*1000:.0f} mm (surge) / {az*1000:.0f} mm (heave) vs water-particle orbit "
                f"{theory*1000:.0f} mm (linear wave theory)")


def check_current_balance() -> tuple[bool, str]:
    """Steady current:"""
    U = 0.3
    env = _env_with(["steady_current", "base_coupling"],
                    {"steady_current": {"speed": U, "direction_deg": 0.0, "elevation_deg": 0.0, "tidal_amplitude": 0.0,
                                        "turbulence": 0.0, "tidal_rotation_deg_per_min": 0.0}})
    p = env.physics
    _hold(env, 40.0)
    bc = env.dist.plugins["base_coupling"]
    thrust = bc.thrust[0]
    # external hydrodynamic force on the vehicle + arm (hull drag model + flow-only drag on the arm)
    rho = env.dist.rho
    hull = 0.5 * rho * bc.cd[0] * bc.area[0] * U * U + 5.0 * U
    arm = env.dist.bodies_for(["arm"])
    arm_drag = float(np.sum(0.5 * rho * env.dist.body_area[arm] * U * U))
    total = hull + arm_drag
    sp = p.data.mocap_pos[p.base_mid]
    err = float(np.linalg.norm(p.base_pose()[0] - sp))     # vehicle frame origin vs set-point (incl. tilt)
    ok = abs(-thrust - total) / total < 0.1 and err < 0.005
    return ok, (f"steady thrust {-thrust:.1f} N vs drag {total:.1f} N (hull {hull:.1f} + arm {arm_drag:.1f}), "
                f"position error {err*1000:.1f} mm")


def check_added_mass_weightless() -> tuple[bool, str]:
    """Added mass changes inertia but not weight: the arm must hold its pose with the same feed-forward (static error
    unchanged)."""
    errs = []
    for on in (False, True):
        env = _env_with(["added_mass"] if on else [], {})
        q0 = env.physics.arm_q()
        _hold(env, 2.0)
        errs.append(float(np.max(np.abs(env.physics.arm_q() - env.ready_q))))
    ok = abs(errs[1] - errs[0]) < 1e-4
    return ok, f"static joint error without/with added mass: {math.degrees(errs[0]):.4f} / {math.degrees(errs[1]):.4f} deg"


def run_all() -> list[tuple[str, bool, str]]:
    out = []
    for name, fn in (("waves: vehicle follows water-particle orbit", check_wave_following),
                     ("current: thrust balances drag, set-point recovered", check_current_balance),
                     ("added mass carries no weight", check_added_mass_weightless)):
        try:
            ok, msg = fn()
        except FloatingPointError as exc:
            ok, msg = False, str(exc)
        out.append((name, ok, msg))
    return out


if __name__ == "__main__":
    for name, ok, msg in run_all():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {msg}")
