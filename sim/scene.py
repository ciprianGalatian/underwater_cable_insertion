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

"""Generate the MuJoCo model (model/*.xml + model/scene_meta.json) from config/scene.yaml."""
from __future__ import annotations

import json
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .config import MODEL_DIR, ROOT, normalize_scene
from .geometry import look_at_xyaxes, mat_to_quat, rpy_deg_to_mat

DYN = {"contype": "1", "conaffinity": "3"}
ENV = {"contype": "2", "conaffinity": "0"}
SOLREF = "0.004 1"
SOLIMP = "0.95 0.99 0.001 0.5 2"

# Gripper geometry (gripper frame: origin at Sawyer flange, +z approach, +y = finger closing axis)
PALM_BOTTOM_Z = 0.052
PAD_HALF = (0.012, 0.002, 0.016)
PAD_CENTER_Z = 0.050          # relative to finger body
LINK_HALF = (0.012, 0.004, 0.034)
TCP_Z = PALM_BOTTOM_Z + PAD_CENTER_Z  # 0.102 m: grasp centre between the pads
FINGERTIP_Z = PALM_BOTTOM_Z + 2 * LINK_HALF[2]
PAD_GAP_AT_ZERO = 0.004        # distance between pad faces when the joints are at 0


def _f(*values) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)


def _sub(parent: ET.Element, tag: str, **attrs) -> ET.Element:
    clean = {k.rstrip("_"): (v if isinstance(v, str) else _f(*np.atleast_1d(v))) for k, v in attrs.items()
             if v is not None}
    return ET.SubElement(parent, tag, clean)


def _geom(parent, name, gtype, size, pos=(0, 0, 0), quat=None, rgba=(0.5, 0.5, 0.5, 1), cls=None,
          collide="env", friction=None, mass=None, fromto=None, extra=None):
    attrs = {"name": name, "type": gtype, "size": _f(*size), "rgba": _f(*rgba)}
    if fromto is not None:
        attrs["fromto"] = _f(*fromto)
    else:
        attrs["pos"] = _f(*pos)
    if quat is not None:
        attrs["quat"] = _f(*quat)
    attrs.update(ENV if collide == "env" else DYN)
    attrs["solref"] = SOLREF
    attrs["solimp"] = SOLIMP
    if collide == "env":
        attrs["condim"] = "3"
    else:
        attrs["condim"] = "4"
        attrs["fluidshape"] = "ellipsoid"
    if friction is not None:
        attrs["friction"] = _f(friction, 0.02, 0.0005)
    if mass is not None:
        attrs["mass"] = _f(mass)
    if cls:
        attrs["class"] = cls
    if extra:
        attrs.update(extra)
    return ET.SubElement(parent, "geom", attrs)


# Robot: Sawyer (Menagerie) + UUV hull + cameras + force-limited parallel gripper
def _build_robot(cfg: dict, sawyer_xml: Path, out_dir: Path) -> dict:
    tree = ET.parse(sawyer_xml)
    root = tree.getroot()
    for opt in root.findall("option"):
        root.remove(opt)
    for key in root.findall("keyframe"):
        root.remove(key)

    collision_default = root.find(".//default[@class='collision']/geom")
    collision_default.set("contype", "1")
    collision_default.set("conaffinity", "3")
    collision_default.set("fluidshape", "ellipsoid")
    collision_default.set("solref", SOLREF)
    collision_default.set("solimp", SOLIMP)

    worldbody = root.find("worldbody")
    for light in worldbody.findall("light"):
        worldbody.remove(light)
    base = worldbody.find("body[@name='base']")
    # The UUV is a free-floating rigid body (neutrally trimmed) held at its station-keeping set-point by a
    # stiff weld to the mocap body 'uuv_target' (= the vehicle's position controller + thrusters).
    # Moving the set-point moves the vehicle with real velocities (contacts/friction behave), and arm
    # reaction forces deflect the vehicle slightly, as on a real hovering intervention vehicle.
    base_pos = _f(*cfg["robot"]["base_pos"])
    base_quat = _f(*mat_to_quat(rpy_deg_to_mat(cfg["robot"]["base_rpy"])))
    base.set("pos", base_pos)
    base.set("quat", base_quat)
    base.set("gravcomp", "1")
    inertial = base.find("inertial")
    if inertial is not None:
        base.remove(inertial)
    uuv = cfg["robot"].get("uuv", {})
    m_uuv = float(uuv.get("mass", 250.0))
    hs0 = np.array(cfg["robot"]["uuv_hull"]["size"], float)
    ho0 = np.array(cfg["robot"]["uuv_hull"]["offset"], float)
    ixx = m_uuv / 3.0 * np.array([hs0[1] ** 2 + hs0[2] ** 2, hs0[0] ** 2 + hs0[2] ** 2, hs0[0] ** 2 + hs0[1] ** 2])
    base.insert(0, ET.Element("inertial", {"pos": _f(*ho0), "mass": _f(m_uuv), "diaginertia": _f(*ixx)}))
    # 6 DoF as 3 slides + 3 hinges (surge, sway, heave, yaw, pitch, roll in the vehicle's nominal axes).
    # Unlike a free joint this lets the per-axis hydrodynamic ADDED MASS be represented exactly as joint
    # armature (inertia without weight). Values are set at run time by the base_coupling plug-in.
    joints = [("uuv_surge", "slide", "1 0 0"), ("uuv_sway", "slide", "0 1 0"), ("uuv_heave", "slide", "0 0 1"),
              ("uuv_yaw", "hinge", "0 0 1"), ("uuv_pitch", "hinge", "0 1 0"), ("uuv_roll", "hinge", "1 0 0")]
    for k, (jn, jt, ax) in enumerate(joints):
        base.insert(1 + k, ET.Element("joint", {"name": jn, "type": jt, "axis": ax, "pos": _f(*ho0),
                                                 "armature": "0", "damping": "0", "limited": "false"}))
    target = ET.Element("body", {"name": "uuv_target", "mocap": "true", "pos": base_pos, "quat": base_quat})
    worldbody.append(target)
    eq = root.find("equality") or ET.SubElement(root, "equality")
    tc = float(uuv.get("station_keeping_timeconst", 0.03))
    ET.SubElement(eq, "weld", {"name": "uuv_station_keeping", "body1": "base", "body2": "uuv_target",
                               "solref": _f(tc, 1.0), "solimp": "0.95 0.99 0.001 0.5 2"})

    # UUV hull and camera mast (environment class: moves kinematically with the base).
    hull = cfg["robot"]["uuv_hull"]
    hs, ho = np.array(hull["size"], float), np.array(hull["offset"], float)
    _geom(base, "uuv_hull", "box", hs, pos=ho, rgba=(0.95, 0.62, 0.08, 1), friction=0.8,
          extra={"material": "uuv_paint", "fluidshape": "ellipsoid"})  # coefficients zeroed at run time:
    # the hull hydrodynamics (drag, centre of pressure, added mass, restoring) come from the UUV model.
    _geom(base, "uuv_skid_left", "box", (hs[0] * 0.95, 0.025, 0.03), pos=ho + [0, hs[1] - 0.04, -hs[2] - 0.03],
          rgba=(0.2, 0.2, 0.22, 1))
    _geom(base, "uuv_skid_right", "box", (hs[0] * 0.95, 0.025, 0.03), pos=ho + [0, -hs[1] + 0.04, -hs[2] - 0.03],
          rgba=(0.2, 0.2, 0.22, 1))
    for i, y in enumerate((hs[1] * 0.6, -hs[1] * 0.6)):
        _geom(base, f"uuv_thruster_{i}", "cylinder", (0.06, 0.05), pos=ho + [-hs[0] - 0.05, y, 0.0],
              quat=mat_to_quat(rpy_deg_to_mat([0, 90, 0])), rgba=(0.15, 0.15, 0.17, 1))

    hc = cfg["cameras"]["hull_camera"]
    cam_pos = np.array(hc["pos"], float)
    mast_top = cam_pos[2] - 0.035
    if mast_top > ho[2] + hs[2] + 0.01:
        mast_half = (mast_top - (ho[2] + hs[2])) / 2
        _geom(base, "hull_camera_mast", "box", (0.012, 0.012, mast_half),
              pos=(cam_pos[0] - 0.01, cam_pos[1], ho[2] + hs[2] + mast_half), rgba=(0.2, 0.2, 0.22, 1))
    fwd = np.array(hc["look_at"], float) - cam_pos
    fwd /= np.linalg.norm(fwd)
    # housing sits behind the lens, aligned with the viewing direction (lens 4 mm in front of it)
    xy = look_at_xyaxes(cam_pos, hc["look_at"])
    cx, cy = np.array(xy[:3]), np.array(xy[3:])
    R_cam = np.column_stack([cx, cy, np.cross(cx, cy)])          # camera looks along -z
    _geom(base, "hull_camera_housing", "box", (0.03, 0.02, 0.022), pos=cam_pos - fwd * 0.026,
          quat=mat_to_quat(R_cam), rgba=(0.1, 0.1, 0.12, 1))
    _sub(base, "camera", name="hull_camera", pos=cam_pos, fovy=str(float(hc["fovy"])),
         xyaxes=look_at_xyaxes(cam_pos, hc["look_at"]), mode="fixed")
    # UUV flood lights (move with the vehicle)
    for i, y in enumerate((0.22, -0.22)):
        lp = np.array([ho[0] + hs[0] - 0.02, y, ho[2] + hs[2] + 0.06])
        target = np.array([0.6, 0.0, -0.05])
        d = (target - lp) / np.linalg.norm(target - lp)
        _sub(base, "light", name=f"uuv_light_{i}", pos=lp, dir=d, cutoff="55", exponent="6",
             diffuse=_f(0.55, 0.6, 0.6), specular=_f(0.15, 0.15, 0.15), castshadow="true",
             attenuation=_f(1, 0.0, 0.25))

    # gripper
    g = cfg["robot"]["gripper"]
    right_l6 = root.find(".//body[@name='right_l6']")
    site = right_l6.find("site[@name='attachment_site']")
    q_open = (float(g["max_opening"]) - PAD_GAP_AT_ZERO) / 2.0
    pad_hx = float(g.get("pad_length", 0.044)) / 2.0     # pad extent along the gripped object
    pad_half = (pad_hx, PAD_HALF[1], PAD_HALF[2])
    link_half = (pad_hx, LINK_HALF[1], LINK_HALF[2])
    finger_mass = 0.05
    base_mass = max(0.1, float(g["mass"]) - 2 * finger_mass)
    gripper = _sub(right_l6, "body", name="gripper", pos=site.get("pos"), quat=site.get("quat"))
    _sub(gripper, "inertial", pos=(0, 0, 0.03), mass=base_mass,
         diaginertia=(base_mass * 0.0012, base_mass * 0.0008, base_mass * 0.0010))
    _sub(gripper, "site", name="ft_site", pos=(0, 0, 0), size="0.006", rgba="1 1 0 0.4", group="4")
    _sub(gripper, "site", name="tcp", pos=(0, 0, TCP_Z), size="0.004", rgba="1 0 0 0.6", group="4")
    _geom(gripper, "gripper_flange", "cylinder", (0.038, 0.010), pos=(0, 0, 0.010),
          rgba=(0.35, 0.37, 0.4, 1), collide="dyn", mass=0)
    _geom(gripper, "gripper_palm", "box", (max(0.022, pad_hx), q_open + 0.018, 0.016), pos=(0, 0, 0.036),
          rgba=(0.20, 0.33, 0.45, 1), collide="dyn", mass=0)
    wc = cfg["cameras"]["wrist_camera"]
    wpos = np.array(wc["pos"], float)
    wfwd = np.array(wc["look_at"], float) - wpos
    wfwd /= np.linalg.norm(wfwd)
    _geom(gripper, "wrist_camera_housing", "box", (0.012, 0.016, 0.012), pos=wpos - wfwd * 0.020,
          rgba=(0.08, 0.08, 0.1, 1), collide="dyn", mass=0)
    _sub(gripper, "camera", name="wrist_camera", pos=wpos, fovy=str(float(wc["fovy"])),
         xyaxes=look_at_xyaxes(wpos, wc["look_at"], up=(0, 0, -1)), mode="fixed")
    for side, sgn in (("left", 1.0), ("right", -1.0)):
        fb = _sub(gripper, "body", name=f"finger_{side}", pos=(0, 0, PALM_BOTTOM_Z))
        _sub(fb, "inertial", pos=(0, sgn * 0.008, 0.035), mass=finger_mass, diaginertia="2e-5 2e-5 6e-6")
        _sub(fb, "joint", name=f"finger_{side}_joint", type="slide", axis=(0, sgn, 0),
             range=(0, q_open), damping="4", armature="0.1", frictionloss="0.3")
        _geom(fb, f"finger_{side}_link", "box", link_half,
              pos=(0, sgn * (PAD_GAP_AT_ZERO / 2 + 2 * PAD_HALF[1] + LINK_HALF[1]), LINK_HALF[2]),
              rgba=(0.55, 0.6, 0.66, 1), collide="dyn", mass=0)
        _geom(fb, f"finger_{side}_pad", "box", pad_half,
              pos=(0, sgn * (PAD_GAP_AT_ZERO / 2 + PAD_HALF[1]), PAD_CENTER_Z),
              rgba=(0.08, 0.08, 0.09, 1), collide="dyn", friction=float(g["pad_friction"]), mass=0,
              extra={"condim": "4", "priority": "1"})

    tendon = root.find("tendon") or ET.SubElement(root, "tendon")
    fixed = _sub(tendon, "fixed", name="grip_tendon")
    _sub(fixed, "joint", joint="finger_left_joint", coef="0.5")
    _sub(fixed, "joint", joint="finger_right_joint", coef="0.5")
    equality = root.find("equality")
    _sub(equality, "joint", name="finger_coupling", joint1="finger_left_joint", joint2="finger_right_joint",
         polycoef="0 1 0 0 0", solref="0.004 1")

    actuator = root.find("actuator")
    # Arm servos: widen ctrlrange so a feed-forward torque can be added as ctrl offset (tau/kp);
    # the physical torque limit is still forcerange.
    for act in actuator.findall("general"):
        lo, hi = (float(v) for v in act.get("ctrlrange").split())
        act.set("ctrlrange", _f(lo - 0.6, hi + 0.6))
    kp_g = 3000.0
    grip_force = float(g["grip_force"])
    _sub(actuator, "general", name="gripper", tendon="grip_tendon", ctrlrange=(-0.03, q_open),
         forcerange=(-2 * grip_force, 2 * grip_force), gainprm=_f(kp_g), biasprm=_f(0, -kp_g, -80),
         dyntype="none", biastype="affine", gaintype="fixed")
    sensor = root.find("sensor") or ET.SubElement(root, "sensor")
    _sub(sensor, "force", name="wrist_force", site="ft_site")
    _sub(sensor, "torque", name="wrist_torque", site="ft_site")

    # Placeholder so MuJoCo allocates gravity-compensation (= buoyancy) for these bodies;
    # LabPhysics sets the physical value rho*V/m at load time.
    for b in base.iter("body"):
        if b is not base:
            b.set("gravcomp", "1")
    ET.indent(tree, space="  ")
    tree.write(out_dir / "sawyer_gripper.xml", encoding="utf-8", xml_declaration=True)
    return {
        "tcp_z": TCP_Z,
        "fingertip_z": FINGERTIP_Z,
        "finger_open_q": q_open,
        "pad_gap_at_zero": PAD_GAP_AT_ZERO,
        "pad_half": pad_half,
        "grip_force": grip_force,
        "palm_bottom_z": PALM_BOTTOM_Z,
    }


# Cable path utilities
def _catmull_rom(points: np.ndarray, samples_per_span: int = 40) -> np.ndarray:
    """Centripetal Catmull-Rom spline through all points (no overshoot, no cusps)."""
    pts = np.asarray(points, float)
    if len(pts) < 3:
        t = np.linspace(0, 1, samples_per_span * max(1, len(pts) - 1) + 1)[:, None]
        return pts[0] * (1 - t) + pts[-1] * t
    ext = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
    out = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        t0 = 0.0
        t1 = t0 + max(np.linalg.norm(p1 - p0), 1e-9) ** 0.5
        t2 = t1 + max(np.linalg.norm(p2 - p1), 1e-9) ** 0.5
        t3 = t2 + max(np.linalg.norm(p3 - p2), 1e-9) ** 0.5
        for t in np.linspace(t1, t2, samples_per_span, endpoint=False):
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    out.append(pts[-1])
    return np.asarray(out)


def _resample(poly: np.ndarray, n_seg: int) -> np.ndarray:
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    targets = np.linspace(0.0, s[-1], n_seg + 1)
    return np.stack([np.interp(targets, s, poly[:, k]) for k in range(3)], axis=1)


def _parallel_transport_frames(nodes: np.ndarray) -> list[np.ndarray]:
    frames = []
    x = nodes[1] - nodes[0]
    x /= np.linalg.norm(x)
    ref = np.array([0.0, 0.0, 1.0]) if abs(x[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    y = np.cross(ref, x)
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    frames.append(np.stack([x, y, z], axis=1))
    for i in range(1, len(nodes) - 1):
        xn = nodes[i + 1] - nodes[i]
        xn /= np.linalg.norm(xn)
        prev = frames[-1]
        xp = prev[:, 0]
        axis = np.cross(xp, xn)
        s, c = np.linalg.norm(axis), float(np.dot(xp, xn))
        if s < 1e-10:
            rot = np.eye(3)
        else:
            k = axis / s
            kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            rot = np.eye(3) + s * kx + (1 - c) * kx @ kx
        frames.append(rot @ prev)
    return frames


def connector_geometry(cfg: dict) -> dict:
    c = cfg["connector"]
    lh, wh, hh = c["housing_size"]
    ln, wn, hn = c["nose_size"]
    lb, rb = float(c["boot_length"]), float(c["boot_radius"])
    return {
        "housing_half": [lh / 2, wh / 2, hh / 2],
        "nose_half": [ln / 2, wn / 2, hn / 2],
        "nose_center_x": lh / 2 + ln / 2,
        "tip_x": lh / 2 + ln,
        "boot_end_x": -(lh / 2 + lb),
        "boot_radius": rb,
        "boot_length": lb,
        "width": wh,
        "mass": float(c["mass"]),
    }


def _cable_points(cfg: dict, cable: dict, conn: dict) -> tuple[np.ndarray, np.ndarray | None]:
    """Control points from anchor to end. Returns (points, connector rotation or None)."""
    anchor = np.array(cable["anchor"]["pos"], float)
    pts = [anchor]
    if cable["anchor"].get("type", "fixed") == "fixed":
        d = np.array(cable["anchor"].get("direction", [-1, 0, 0]), float)
        d /= max(np.linalg.norm(d), 1e-9)
        pts.append(anchor + 0.04 * d)
    pts += [np.array(p, float) for p in cable.get("path", [])]
    plug_rot = None
    if cable["end"] == "connector":
        tray = cfg["tray"]
        plug_rot = rpy_deg_to_mat(tray["rpy"])
        plug_pos = np.array(tray["pos"], float)
        boot_end = plug_pos + plug_rot[:, 0] * conn["boot_end_x"]
        pts.append(boot_end - plug_rot[:, 0] * 0.06)  # leave the boot along the plug axis
        pts.append(boot_end)
    else:
        pts.append(np.array(cable["end"], float))
    return np.asarray(pts), plug_rot


def cable_nodes(cfg: dict, cable: dict, conn: dict) -> tuple[np.ndarray, np.ndarray | None, float]:
    """Node positions of the discretized rod. Returns (nodes, connector rotation or None, free length)."""
    pts, plug_rot = _cable_points(cfg, cable, conn)
    poly = _catmull_rom(pts)
    free_len = float(np.sum(np.linalg.norm(np.diff(poly, axis=0), axis=1)))
    seg = float(cable["segment_length"])
    if cable["anchor"].get("type", "fixed") == "fixed":
        n_seg = max(4, int(round(free_len / seg + 0.5)))
        h = free_len / (n_seg - 0.5)
        d = np.array(cable["anchor"].get("direction", [-1, 0, 0]), float)
        d /= max(np.linalg.norm(d), 1e-9)
        poly = np.vstack([pts[0] - 0.5 * h * d, poly])
    else:
        n_seg = max(4, int(round(free_len / seg)))
    nodes = _resample(poly, n_seg)
    # The spline may dip below the sea floor between floor-level waypoints: keep the rest shape admissible.
    nodes[:, 2] = np.maximum(nodes[:, 2], float(cable["radius"]) + 0.0005)
    return nodes, plug_rot, free_len


def cable_mechanics(cable: dict, seg_len: float, dt: float) -> dict:
    r = float(cable["radius"])
    e, gmod = float(cable["youngs_modulus"]), float(cable["shear_modulus"])
    i_area = math.pi * r ** 4 / 4.0
    j_area = math.pi * r ** 4 / 2.0
    k_bend = e * i_area / seg_len
    k_twist = gmod * j_area / seg_len
    seg_mass = float(cable["density"]) * math.pi * r * r * seg_len
    inertia = seg_mass * seg_len ** 2 / 3.0
    # Explicit elastic forces are stable if omega*dt <= ~0.5: raise rotational inertia (armature) if needed.
    k_max = max(k_bend, k_twist)
    armature = max(1e-7, 4.0 * k_max * dt * dt - inertia)
    i_eff = inertia + armature
    damping = max(float(cable["damping"]), 0.6 * math.sqrt(k_max * i_eff))
    return {"EI": e * i_area, "GJ": gmod * j_area, "k_bend": k_bend, "k_twist": k_twist,
            "segment_mass": seg_mass, "armature": armature, "damping": damping}


# Scene
def _add_tray(world: ET.Element, cfg: dict, conn: dict) -> dict:
    t = cfg["tray"]
    rot = rpy_deg_to_mat(t["rpy"])
    pos = np.array(t["pos"], float)
    body = _sub(world, "body", name="tray", mocap="true", pos=pos, quat=mat_to_quat(rot))
    clr = float(t["clearance"])
    nh, bh = conn["nose_half"], conn["boot_radius"]
    hx = conn["housing_half"][0]
    paint = (0.95, 0.80, 0.10, 1)
    steel = (0.45, 0.50, 0.54, 1)
    support_top = -nh[2]  # nose bottom == boot bottom (both centred on the plug axis)
    deck_z = -0.060
    saddles = {
        "front": (hx + 0.020, conn["tip_x"] - 0.010),
        "rear": (conn["boot_end_x"], conn["boot_end_x"] + 0.017),
    }
    for nm, (x0, x1) in saddles.items():
        xc, xh = (x0 + x1) / 2, (x1 - x0) / 2
        half_w = (nh[1] if nm == "front" else bh) + clr
        base_h = (support_top - deck_z) / 2
        _geom(body, f"tray_saddle_{nm}", "box", (xh, half_w + 0.006, base_h),
              pos=(xc, 0, deck_z + base_h), rgba=steel, friction=0.6)
        for s in (1, -1):
            _geom(body, f"tray_guide_{nm}_{'l' if s > 0 else 'r'}", "box", (xh, 0.003, 0.006),
                  pos=(xc, s * (half_w + 0.003), support_top + 0.006), rgba=paint, friction=0.4)
    deck_half = (0.105, 0.065, 0.005)
    _geom(body, "tray_deck", "box", deck_half, pos=(0, 0, deck_z - 0.005), rgba=paint, friction=0.8)
    leg_top = pos[2] + deck_z - 0.010
    leg_half = leg_top / 2
    for i, (lx, ly) in enumerate(((0.09, 0.05), (0.09, -0.05), (-0.09, 0.05), (-0.09, -0.05))):
        local = np.array([lx, ly, 0.0])
        _geom(body, f"tray_leg_{i}", "box", (0.012, 0.012, leg_half),
              pos=(lx, ly, deck_z - 0.010 - leg_half), rgba=steel)
    return {"pos": pos.tolist(), "rot": rot.tolist(), "support_top": support_top,
            "keypoints_local": [[x, y, z] for x in (-0.105, 0.105) for y in (-0.065, 0.065) for z in (deck_z,)]}


def _add_receptacle(world: ET.Element, cfg: dict, conn: dict) -> dict:
    r = cfg["receptacle"]
    rot = rpy_deg_to_mat(r["rpy"])
    pos = np.array(r["pos"], float)
    body = _sub(world, "body", name="receptacle", mocap="true", pos=pos, quat=mat_to_quat(rot))
    nh = conn["nose_half"]
    clr, depth = float(r["clearance"]), float(r["depth"])
    fd, fe = float(r["funnel_depth"]), float(r["funnel_extra"])
    ay, az = nh[1] + clr, nh[2] + clr          # channel inner half sizes
    t = 0.006                                   # wall thickness
    fr = float(r["friction"])
    metal = (0.70, 0.74, 0.78, 1)
    dark = (0.25, 0.28, 0.30, 1)
    orange = (0.95, 0.45, 0.06, 1)
    # Channel walls (+x = insertion direction, mouth plane x = 0)
    _geom(body, "rec_wall_left", "box", (depth / 2, t / 2, az + t), pos=(depth / 2, ay + t / 2, 0), rgba=metal, friction=fr)
    _geom(body, "rec_wall_right", "box", (depth / 2, t / 2, az + t), pos=(depth / 2, -ay - t / 2, 0), rgba=metal, friction=fr)
    _geom(body, "rec_wall_top", "box", (depth / 2, ay, t / 2), pos=(depth / 2, 0, az + t / 2), rgba=metal, friction=fr)
    _geom(body, "rec_wall_bottom", "box", (depth / 2, ay, t / 2), pos=(depth / 2, 0, -az - t / 2), rgba=metal, friction=fr)
    _geom(body, "rec_backstop", "box", (t / 2, ay + t, az + t), pos=(depth + t / 2, 0, 0), rgba=dark, friction=fr)
    # Funnel: four inclined plates from the mouth (x=-fd, half size a+fe) to the channel (x=0, half size a)
    ang = math.atan2(fe, fd)
    plate_len = math.hypot(fd, fe)
    for name, axis, sgn, a in (("left", 1, 1, ay), ("right", 1, -1, ay), ("top", 2, 1, az), ("bottom", 2, -1, az)):
        # inner surface goes from (-fd, a+fe) to (0, a); shift plate centre outward by t/2 along its normal
        mid_x, mid_l = -fd / 2, a + fe / 2
        nrm_x, nrm_l = math.sin(ang), math.cos(ang)   # outward normal in (x, lateral) plane
        cx, cl = mid_x + nrm_x * t / 2, mid_l + nrm_l * t / 2
        other = az if axis == 1 else ay
        if axis == 1:
            p = (cx, sgn * cl, 0.0)
            q = mat_to_quat(rpy_deg_to_mat([0, 0, -sgn * math.degrees(ang)]))
            size = (plate_len / 2, t / 2, other + fe + t)
        else:
            p = (cx, 0.0, sgn * cl)
            q = mat_to_quat(rpy_deg_to_mat([0, sgn * math.degrees(ang), 0]))
            size = (plate_len / 2, ay + fe + t, t / 2)
        _geom(body, f"rec_funnel_{name}", "box", size, pos=p, quat=q, rgba=metal, friction=fr)
    # Face plate framing the funnel mouth (orange flange, 4 bars) and housing block behind the walls
    m_y, m_z = ay + fe + t, az + fe + t
    fh = float(r.get("face_half", 0.036))
    ft = 0.006
    xface = -fd - ft / 2
    _geom(body, "rec_face_top", "box", (ft / 2, fh, (fh - m_z) / 2), pos=(xface, 0, (fh + m_z) / 2), rgba=orange)
    _geom(body, "rec_face_bottom", "box", (ft / 2, fh, (fh - m_z) / 2), pos=(xface, 0, -(fh + m_z) / 2), rgba=orange)
    _geom(body, "rec_face_left", "box", (ft / 2, (fh - m_y) / 2, m_z), pos=(xface, (fh + m_y) / 2, 0), rgba=orange)
    _geom(body, "rec_face_right", "box", (ft / 2, (fh - m_y) / 2, m_z), pos=(xface, -(fh + m_y) / 2, 0), rgba=orange)
    # Mounting post to the sea floor (below the channel, never in the plug path)
    post_top = -az - t
    post_len = pos[2] + post_top
    _geom(body, "rec_post", "box", (0.020, 0.020, post_len / 2), pos=(depth / 2, 0, post_top - post_len / 2), rgba=dark)
    _geom(body, "rec_foot", "box", (0.08, 0.08, 0.008), pos=(depth / 2, 0, -pos[2] + 0.008), rgba=dark)
    kp = [[xface - ft / 2, y, z] for y in (-fh, fh) for z in (-fh, fh)]
    kp += [[0.0, y, z] for y in (-ay, ay) for z in (-az, az)]
    kp += [[depth + t, y, z] for y in (-(ay + t), ay + t) for z in (-(az + t), az + t)]
    return {"pos": pos.tolist(), "rot": rot.tolist(), "depth": depth, "channel_half": [ay, az],
            "funnel_depth": fd, "funnel_extra": fe, "face_half": fh, "face_x": xface - ft / 2,
            "keypoints_local": kp}


def _add_connector(parent: ET.Element, conn: dict, pos_local, quat_local) -> dict:
    body = _sub(parent, "body", name="connector", pos=pos_local, quat=quat_local, gravcomp="1")
    _sub(body, "site", name="connector_grasp", pos=(0, 0, 0), size="0.003", rgba="0 1 0 0.5", group="4")
    _sub(body, "site", name="connector_tip", pos=(conn["tip_x"], 0, 0), size="0.003", rgba="1 0 0 0.5", group="4")
    hh, nh = conn["housing_half"], conn["nose_half"]
    vol_h = 8 * hh[0] * hh[1] * hh[2]
    vol_n = 8 * nh[0] * nh[1] * nh[2]
    rb, lb = conn["boot_radius"], conn["boot_length"]
    vol_b = math.pi * rb * rb * (lb - rb) + 4 / 3 * math.pi * rb ** 3
    total = vol_h + vol_n + vol_b
    m = conn["mass"]
    tip_len = 0.008
    _geom(body, "connector_housing", "box", hh, rgba=(0.95, 0.42, 0.05, 1), collide="dyn",
          friction=0.6, mass=m * vol_h / total)
    _geom(body, "connector_nose", "box", (nh[0] - tip_len / 2, nh[1], nh[2]),
          pos=(conn["nose_center_x"] - tip_len / 2, 0, 0), rgba=(0.78, 0.80, 0.82, 1), collide="dyn",
          friction=0.4, mass=m * vol_n / total * (1 - tip_len / (2 * nh[0])))
    _geom(body, "connector_nose_tip", "box", (tip_len / 2, nh[1], nh[2]),
          pos=(conn["tip_x"] - tip_len / 2, 0, 0), rgba=(0.85, 0.10, 0.08, 1), collide="dyn",
          friction=0.4, mass=m * vol_n / total * tip_len / (2 * nh[0]))
    x0 = -hh[0]
    _geom(body, "connector_boot", "capsule", (rb,), fromto=(x0 - 0.0, 0, 0, conn["boot_end_x"] + rb, 0, 0),
          rgba=(0.12, 0.12, 0.13, 1), collide="dyn", friction=0.6, mass=m * vol_b / total)
    hx, hy, hz = hh
    kp = [[x, y, z] for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)]
    kp += [[conn["tip_x"], y, z] for y in (-nh[1], nh[1]) for z in (-nh[2], nh[2])]
    kp += [[conn["tip_x"], 0, 0], [conn["boot_end_x"], 0, 0]]
    return {"keypoints_local": kp}


def _add_cable(world: ET.Element, ext_plugin: ET.Element, cfg: dict, cable: dict, conn: dict, dt: float) -> dict:
    nodes, plug_rot, free_len = cable_nodes(cfg, cable, conn)
    n_seg = len(nodes) - 1
    seg_lens = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
    frames = _parallel_transport_frames(nodes)
    mech = cable_mechanics(cable, float(np.mean(seg_lens)), dt)
    name = cable["name"]
    inst = _sub(ext_plugin, "instance", name=f"{name}_elastic")
    _sub(inst, "config", key="twist", value=f"{float(cable['shear_modulus']):.6g}")
    _sub(inst, "config", key="bend", value=f"{float(cable['youngs_modulus']):.6g}")
    _sub(inst, "config", key="vmax", value="0")
    r = float(cable["radius"])
    rgba = cable["color"]
    fixed = cable["anchor"].get("type", "fixed") == "fixed"
    if fixed:
        parent = _sub(world, "body", name=f"{name}_anchor", mocap="true", pos=nodes[0], quat=mat_to_quat(frames[0]))
        h0 = float(np.linalg.norm(nodes[1] - nodes[0]))
        gl = h0 / 2 + 0.006   # gland spans from 6 mm behind node 0 to the clamp face (anchor.pos)
        _geom(parent, f"{name}_gland", "box", (gl / 2, r + 0.006, r + 0.006), pos=(h0 / 2 - gl / 2, 0, 0),
              rgba=(0.15, 0.15, 0.16, 1))
        rel_pos, rel_rot = np.zeros(3), np.eye(3)
    else:
        parent = world
        rel_pos, rel_rot = nodes[0], frames[0]
    body_names = []
    for i in range(n_seg):
        b = _sub(parent, "body", name=f"{name}_B{i}", pos=rel_pos, quat=mat_to_quat(rel_rot), gravcomp="1")
        body_names.append(f"{name}_B{i}")
        if i == 0 and not fixed:
            _sub(b, "freejoint", name=f"{name}_root")
        elif i > 0:
            _sub(b, "joint", name=f"{name}_J{i}", type="ball", damping=mech["damping"], armature=mech["armature"])
        _geom(b, f"{name}_G{i}", "capsule", (r,), fromto=(0, 0, 0, seg_lens[i], 0, 0), rgba=rgba,
              collide="dyn", friction=float(cable["friction"]),
              mass=float(cable["density"]) * math.pi * r * r * seg_lens[i],
              extra={"condim": "3"})
        _sub(b, "plugin", instance=f"{name}_elastic")
        if i + 1 < n_seg:
            rel_pos = np.array([seg_lens[i], 0, 0])
            rel_rot = frames[i].T @ frames[i + 1]
        parent = b
    # Adjacent segments overlap at their joints by construction: exclude them explicitly (as MuJoCo's own
    # composite cable does) so this holds on every MuJoCo version, also for a segment welded to an anchor.
    info_excludes = [(body_names[i], body_names[i + 1]) for i in range(n_seg - 1)]
    if fixed:
        info_excludes.append((f"{name}_anchor", body_names[0]))
        if n_seg > 1:
            info_excludes.append((f"{name}_anchor", body_names[1]))
    info = {"name": name, "n_segments": n_seg, "bodies": body_names, "length": free_len,
            "excludes": info_excludes,
            "radius": r, "anchor_fixed": fixed, "nodes": nodes.tolist(), **mech,
            "youngs_modulus": float(cable["youngs_modulus"]), "shear_modulus": float(cable["shear_modulus"])}
    if plug_rot is not None:
        last = frames[-1]
        plug_pos = np.array(cfg["tray"]["pos"], float)
        rel = last.T @ (plug_pos - nodes[-2])
        info["connector"] = _add_connector(parent, conn, rel, mat_to_quat(last.T @ plug_rot))
    return info


def _add_editor_markers(world: ET.Element, cfg: dict) -> list:
    """Draggable, non-colliding handles for cable shape points (scene editor only)."""
    markers = []
    for c in cfg["cables"]:
        rgba = list(c["color"][:3]) + [0.45]
        pts = [("wp", i, p) for i, p in enumerate(c.get("path", []))]
        if c["end"] != "connector":
            pts.append(("end", 0, c["end"]))
        if c["anchor"].get("type", "fixed") != "fixed":
            pts.append(("anchor", 0, c["anchor"]["pos"]))
        for kind, i, p in pts:
            name = f"edit__{c['name']}__{kind}__{i}"
            b = _sub(world, "body", name=name, mocap="true", pos=p)
            _sub(b, "geom", name=name + "_g", type="sphere", size="0.014", rgba=_f(*rgba), contype="0",
                 conaffinity="0", group="1", density="0")
            markers.append({"body": name, "cable": c["name"], "kind": kind, "index": i})
    return markers


def build_scene(cfg: dict | None = None, out_dir: Path | None = None, menagerie: Path | None = None,
                copy_assets: bool = True, editor_markers: bool = False) -> dict:
    """Write sawyer_gripper.xml, scene.xml and scene_meta.json. Returns the meta dict."""
    from .config import load_scene
    cfg = normalize_scene(cfg) if cfg is not None else load_scene()
    out_dir = Path(out_dir) if out_dir else MODEL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    menagerie = Path(menagerie) if menagerie else (ROOT.parent / "mujoco_menagerie")
    sawyer_src = menagerie / "rethink_robotics_sawyer"
    assets_dst = out_dir / "assets"
    cached_xml = out_dir / "sawyer_menagerie.xml"   # untouched copy of the official model
    if not (sawyer_src / "sawyer.xml").exists() and out_dir != MODEL_DIR and (MODEL_DIR / "assets").exists():
        sawyer_src = MODEL_DIR  # reuse the cached copy of the main model (editor working dir)
        if not (out_dir / "assets").exists():
            shutil.copytree(MODEL_DIR / "assets", out_dir / "assets")
        if not cached_xml.exists():
            shutil.copyfile(MODEL_DIR / "sawyer_menagerie.xml", cached_xml)
    if (sawyer_src / "sawyer.xml").exists():
        if copy_assets and not assets_dst.exists():
            shutil.copytree(sawyer_src / "assets", assets_dst)
        if not cached_xml.exists():
            shutil.copyfile(sawyer_src / "sawyer.xml", cached_xml)
    if not cached_xml.exists() or not assets_dst.exists():
        raise FileNotFoundError(
            f"Could not find the Menagerie Sawyer model at {sawyer_src}. "
            "Pass --menagerie <path to mujoco_menagerie> (needed only for the first build).")
    robot_meta = _build_robot(cfg, cached_xml, out_dir)

    dt = float(cfg["simulation"]["timestep"])
    water = cfg["water"]
    root = ET.Element("mujoco", {"model": "cable_rl"})
    _sub(root, "include", file="sawyer_gripper.xml")
    _sub(root, "option", timestep=_f(dt), integrator="Euler", cone="elliptic", impratio="10",
         density=_f(water["density"] if water["enabled"] else 0.0),
         viscosity=_f(water["viscosity"] if water["enabled"] else 0.0),
         wind=_f(*(water["current"] if water["enabled"] else [0, 0, 0])))
    _sub(root, "size", memory="256M")
    ext = _sub(root, "extension")
    ext_plugin = _sub(ext, "plugin", plugin="mujoco.elasticity.cable")
    _sub(root, "statistic", center="0.65 0 0.3", extent="1.4")
    visual = _sub(root, "visual")
    _sub(visual, "headlight", ambient=_f(0.22, 0.28, 0.32), diffuse=_f(0.35, 0.40, 0.42), specular=_f(0.05, 0.05, 0.05))
    _sub(visual, "map", fogstart="1.6", fogend="4.5", znear="0.01", shadowclip="3")
    _sub(visual, "rgba", haze=_f(0.03, 0.18, 0.25, 1), fog=_f(0.03, 0.17, 0.24, 1))
    _sub(visual, "quality", shadowsize="4096", offsamples="8")
    _sub(visual, "global", offwidth="1280", offheight="960", azimuth="150", elevation="-22")
    asset = _sub(root, "asset")
    _sub(asset, "texture", type="skybox", builtin="gradient", rgb1=_f(0.10, 0.35, 0.45), rgb2=_f(0.0, 0.03, 0.06),
         width="512", height="3072")
    _sub(asset, "texture", name="sand", type="2d", builtin="flat", rgb1=_f(0.52, 0.48, 0.38),
         mark="random", random="0.25", markrgb=_f(0.40, 0.37, 0.29), width="512", height="512")
    _sub(asset, "material", name="sand", texture="sand", texrepeat="12 12", texuniform="true", reflectance="0.02")
    _sub(asset, "material", name="uuv_paint", rgba=_f(0.95, 0.62, 0.08, 1), specular="0.4", shininess="0.3")

    world = _sub(root, "worldbody")
    fl = cfg["seafloor"]
    _sub(world, "geom", name="seafloor", type="plane", size=_f(*fl["size"], 0.1), material="sand",
         friction=_f(fl["friction"], 0.02, 0.0005), solref=SOLREF, solimp=SOLIMP, condim="3", **ENV)
    _sub(world, "light", name="sun", pos="0.6 0 3.0", dir="0 0 -1", directional="true",
         diffuse=_f(0.35, 0.45, 0.5), specular=_f(0.05, 0.05, 0.05), castshadow="true")

    conn = connector_geometry(cfg)
    tray_meta = _add_tray(world, cfg, conn)
    rec_meta = _add_receptacle(world, cfg, conn)
    jb = cfg["junction_box"]
    jb_body = _sub(world, "body", name="junction_box", mocap="true", pos=jb["pos"])
    _geom(jb_body, "junction_box_geom", "box", jb["size"], rgba=(0.95, 0.80, 0.10, 1))
    _geom(jb_body, "junction_box_lid", "box", (jb["size"][0] + 0.01, jb["size"][1] + 0.01, 0.012),
          pos=(0, 0, jb["size"][2] + 0.012), rgba=(0.2, 0.2, 0.22, 1))

    cables_meta = []
    for cable in cfg["cables"]:
        cables_meta.append(_add_cable(world, ext_plugin, cfg, cable, conn, dt))
    if not cfg["cables"]:
        root.remove(ext)

    contact_el = _sub(root, "contact")
    for c in cables_meta:
        for b1, b2 in c["excludes"]:
            _sub(contact_el, "exclude", body1=b1, body2=b2)
        if "connector" in c and c["n_segments"] > 1:
            _sub(contact_el, "exclude", body1=c["bodies"][-2], body2="connector")

    markers_meta = _add_editor_markers(world, cfg) if editor_markers else []

    props_meta = []
    for p in cfg["props"]:
        body = _sub(world, "body", name=p["name"], mocap="true", pos=p["pos"],
                    quat=mat_to_quat(rpy_deg_to_mat(p["rpy"])))
        size = list(p["size"])
        _geom(body, f"{p['name']}_geom", p["type"], size, rgba=p["color"], friction=float(p["friction"]))
        props_meta.append({"name": p["name"]})

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(out_dir / "scene.xml", encoding="utf-8", xml_declaration=True)

    meta = {
        "config": cfg,
        "robot": robot_meta,
        "connector": {**conn, **next((c["connector"] for c in cables_meta if "connector" in c), {})},
        "tray": tray_meta,
        "receptacle": rec_meta,
        "cables": cables_meta,
        "props": props_meta,
        "editor_markers": markers_meta,
        "target_cable": cfg["task"]["target_cable"],
    }
    (out_dir / "scene_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def _scene_lock(out: Path, timeout: float = 600.0, stale: float = 900.0):
    """Cross-process lock (works on Windows and Linux) so that parallel workers never build the same model folder at
    the same time."""
    import contextlib
    import os
    import time

    @contextlib.contextmanager
    def _lock():
        out.parent.mkdir(parents=True, exist_ok=True)
        lock = out.parent / f".{out.name}.lock"
        t0 = time.time()
        while True:
            try:
                fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                break
            except FileExistsError:
                try:
                    if time.time() - lock.stat().st_mtime > stale:
                        lock.unlink(missing_ok=True)
                        continue
                except FileNotFoundError:
                    continue
                if time.time() - t0 > timeout:
                    raise TimeoutError(f"waited {timeout:.0f} s for {lock} (delete it if no other run is active)")
                time.sleep(0.2)
        try:
            yield
        finally:
            lock.unlink(missing_ok=True)
    return _lock()


def model_dir_for_scene(scene_yaml: str | Path, force: bool = False) -> Path:
    """Model folder for a scene YAML (model_eval/<name>/); (re)built when missing or older than the YAML or than
    this file (the scene builder)."""
    import os
    from .config import SCENE_YAML, load_scene
    scene_yaml = Path(scene_yaml)
    if scene_yaml.resolve() == Path(SCENE_YAML).resolve():
        return MODEL_DIR
    out = ROOT / "model_eval" / scene_yaml.stem

    def _stale() -> bool:
        xml, meta = out / "scene.xml", out / "scene_meta.json"
        return (force or not xml.exists() or not meta.exists()
                or meta.stat().st_mtime < max(scene_yaml.stat().st_mtime, Path(__file__).stat().st_mtime))

    if not _stale():
        return out
    with _scene_lock(out):
        if not _stale():                       # another process built it while we waited
            return out
        tmp = out.parent / f".{out.name}.build-{os.getpid()}"
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            build_scene(load_scene(scene_yaml), out_dir=tmp)
            old = out.parent / f".{out.name}.old-{os.getpid()}"
            if out.exists():
                out.rename(old)
            tmp.rename(out)
            shutil.rmtree(old, ignore_errors=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return out
