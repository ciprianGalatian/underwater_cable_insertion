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

"""Underwater disturbances as modular plug-ins (config/disturbances.yaml)."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import mujoco
import numpy as np
import yaml

from .config import CONFIG_DIR, _Loader
from .geometry import clip_norm, exp_so3, log_so3, quat_to_mat

DISTURBANCE_YAML = CONFIG_DIR / "disturbances.yaml"
G = 9.81

LEVELS = {
    "uuv": ["steady_current", "internal_waves", "orbital_waves", "thruster_wake", "control_jitter", "mass_shift"],
    "arm": ["link_hydrodynamics", "vortex_shedding", "base_coupling", "added_mass", "turbidity"],
    "object": ["object_hydrodynamics", "wake_interference", "object_buoyancy", "squeeze_film", "wet_friction"],
}
ALL = [n for lv in LEVELS.values() for n in lv]


# configuration
def load_disturbance_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else DISTURBANCE_YAML
    with open(path, "r", encoding="utf-8") as f:
        return yaml.load(f, Loader=_Loader) or {}


def resolve_enabled(cfg_enabled: dict, override: str | None, out_of_scope=()) -> dict:
    """override: None (use YAML) | 'all' | 'none' | 'a,b' (exactly these) | '+a,-b' (modify YAML).
    Disturbances listed as out of scope are left out of 'all' and of uuv / arm / object; they are only
    on when named on their own (e.g. 'all,+turbidity' or '+turbidity')."""
    en = {n: bool((cfg_enabled or {}).get(n, False)) for n in ALL}
    if not override:
        return en
    o = override.strip()
    if o.lower() in ("none", "off", ""):
        return {n: False for n in ALL}
    items = [x.strip() for x in o.split(",") if x.strip()]
    named = {x.lstrip("+-") for x in items}
    if items and items[0].lower() == "all":
        en = {n: True for n in ALL}
        items = items[1:]
    elif not all(x[0] in "+-" for x in items):
        en = {n: False for n in ALL}
        items = ["+" + x.lstrip("+") for x in items]
    for x in items:
        for n in _expand(x[1:]):
            en[n] = x[0] == "+"
    for n in out_of_scope:
        if n not in named:
            en[n] = False
    return en


def _expand(name: str) -> list:
    """A level name (uuv / arm / object) stands for all of its plug-ins."""
    if name in LEVELS:
        return LEVELS[name]
    if name not in ALL:
        raise ValueError(f"Unknown disturbance {name!r}. Known: {', '.join(ALL)} (or uuv / arm / object)")
    return [name]


def sample_params(spec: dict, rng: np.random.Generator) -> dict:
    """[lo, hi] -> uniform; {abs: [lo, hi]} -> magnitude uniform in [lo, hi] with a random sign (an OOD band of a
    sign-symmetric parameter that does not overlap a training range [-lo, lo]); anything else is copied."""
    out = {}
    for k, v in (spec or {}).items():
        if isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
            out[k] = float(rng.uniform(v[0], v[1]))
        elif isinstance(v, dict) and set(v) == {"abs"}:
            lo, hi = v["abs"]
            out[k] = float(rng.uniform(lo, hi)) * (1.0 if rng.random() < 0.5 else -1.0)
        else:
            out[k] = copy.deepcopy(v)
    return out


# severity
# One factor s scales how strong every plug-in is, on top of the sampled profile parameters:
# s = 1 -> as sampled, s = 0 -> that disturbance vanishes, s > 1 -> harsher. Used to find robustness
# margins (the s at which a controller stops completing the task / loses stability).
#   lin          p * s
#   inv          p / s                      (update rates: a harsher disturbance is a slower update)
#   toward:<v>   v + (p - v) * s            (deviation from a harmless value v)
# base_coupling (the floating vehicle itself: the plant, not a disturbance amplitude) is not scaled;
# object_buoyancy scales the deviation from the design buoyancy inside the plug-in.
SEVERITY = {
    "steady_current": {"speed": "lin", "tidal_amplitude": "lin", "turbulence": "lin"},
    "internal_waves": {"amplitude": "lin", "density_jump": "lin", "shear_speed": "lin"},
    "orbital_waves": {"height": "lin"},
    "thruster_wake": {"reach": "lin", "turbulence_intensity": "lin"},
    "control_jitter": {"nav_pos_noise": "lin", "nav_att_noise_deg": "lin", "nav_bias_walk": "lin",
                       "nav_bias_walk_deg": "lin", "deadband": "lin", "quantization": "lin",
                       "thruster_lag": "lin", "update_hz": "inv"},
    "mass_shift": {"cg_shift": "lin", "ballast_force": "lin"},
    "link_hydrodynamics": {"drag_scale": "lin", "lift_scale": "lin"},
    "vortex_shedding": {"lift_coeff": "lin"},
    "base_coupling": {},
    "added_mass": {"ca_arm": "lin", "ca_object": "lin", "ca_cables": "lin"},
    "turbidity": {"attenuation": "lin", "pos_noise_per_m": "lin", "rot_noise_deg_per_m": "lin",
                  "outlier_rate": "lin", "extra_pixel_noise": "lin"},
    "object_hydrodynamics": {"drag_scale": "lin", "lift_scale": "lin"},
    "wake_interference": {"coefficient": "lin"},
    "object_buoyancy": {},
    "squeeze_film": {"viscosity": "lin", "max_force": "lin"},
    "wet_friction": {"wet_factor": "toward:1.0"},
}
_SEVERITY_CLIP = {"outlier_rate": (0.0, 0.5), "wet_factor": (0.02, 1.0), "update_hz": (0.5, 1000.0)}


def apply_severity(name: str, prm: dict, s: float) -> dict:
    s = max(float(s), 0.0)
    out = dict(prm)
    out["_severity"] = s
    if s == 1.0:
        return out
    for k, mode in SEVERITY.get(name, {}).items():
        v = out.get(k)
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            continue
        if mode == "lin":
            v = v * s
        elif mode == "inv":
            v = v / max(s, 1e-3)
        elif mode.startswith("toward:"):
            ref = float(mode.split(":", 1)[1])
            v = ref + (v - ref) * s
        lo, hi = _SEVERITY_CLIP.get(k, (-math.inf, math.inf))
        out[k] = float(min(max(v, lo), hi))
    return out


def apply_vehicle_envelope(name: str, prm: dict, env: dict | None) -> dict:
    """Robust station keeping:"""
    lim = (env or {}).get(name)
    if not isinstance(lim, dict) or not lim:
        return prm
    out = dict(prm)
    for k, (lo, hi) in lim.items():
        v = out.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = float(min(max(v, -math.inf if lo is None else lo), math.inf if hi is None else hi))
    return out


def resolve_severity(severity, default: float = 1.0) -> dict:
    """float -> same factor for every plug-in; dict -> per plug-in (or level name), others default."""
    if severity is None:
        severity = default
    if isinstance(severity, (int, float)):
        return {n: float(severity) for n in ALL}
    out = {n: float(default) for n in ALL}
    for k, v in severity.items():
        for n in _expand(k):
            out[n] = float(v)
    return out


class SmoothNoise:
    """Band-limited noise (sum of n sinusoids per axis): smooth, zero-mean, std sigma, periods tau x [0.5, 2].
    It fades in over RAMP seconds from its first evaluation (no jump when a disturbance starts). The earlier version
    subtracted the value at t = 0, which left a random constant offset (not zero-mean, std ~ sqrt(2) sigma) and used
    periods of 2 pi tau instead of tau."""
    RAMP = 0.5

    def __init__(self, rng, sigma, tau: float, n: int = 5):
        self.sigma = np.atleast_1d(np.asarray(sigma, float))
        k = len(self.sigma)
        self.freq = rng.uniform(0.5, 2.0, size=(k, n)) / max(tau, 1e-3)
        self.phase = rng.uniform(0, 2 * math.pi, size=(k, n))
        self.amp = self.sigma[:, None] * math.sqrt(2.0 / n) * np.ones((k, n))
        self.t0 = None

    def _ramp(self, t: float) -> tuple[float, float]:
        if self.t0 is None:
            self.t0 = t
        x = max(t - self.t0, 0.0) / self.RAMP
        if x >= 1.0:
            return 1.0, 0.0
        return 0.5 - 0.5 * math.cos(math.pi * x), 0.5 * math.pi * math.sin(math.pi * x) / self.RAMP

    def __call__(self, t: float) -> np.ndarray:
        g, _ = self._ramp(t)
        return g * np.sum(self.amp * np.sin(2 * math.pi * self.freq * t + self.phase), axis=1)

    def rate(self, t: float) -> np.ndarray:
        g, dg = self._ramp(t)
        arg = 2 * math.pi * self.freq * t + self.phase
        return (g * np.sum(self.amp * 2 * math.pi * self.freq * np.cos(arg), axis=1)
                + dg * np.sum(self.amp * np.sin(arg), axis=1))


def _unit(deg_azimuth: float, deg_elevation: float = 0.0) -> np.ndarray:
    a, e = math.radians(deg_azimuth), math.radians(deg_elevation)
    return np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])


# plug-in base
class Disturbance:
    name = ""
    level = ""

    def __init__(self, mgr: "DisturbanceManager"):
        self.mgr = mgr
        self.p: dict = {}
        self.active = False
        self.stats: dict = {}

    def reset(self, params: dict, rng: np.random.Generator):   # sample internal state, change model params
        self.p = params

    def flow(self, t: float) -> np.ndarray:                     # ambient (uniform) flow contribution [m/s]
        return np.zeros(3)

    def flow_accel(self, t: float) -> np.ndarray:               # its time derivative [m/s^2]
        return np.zeros(3)

    def substep(self, t: float, dt: float):                     # forces into mgr.xfrc / mgr.extra_flow
        pass

    def control(self, t: float, dt: float):                     # 50 Hz updates
        pass

    def _stat_max(self, key: str, value: float):
        self.stats[key] = max(self.stats.get(key, 0.0), float(value))


# UUV level
class SteadyCurrent(Disturbance):
    """Steady + tidal current with slow turbulence."""
    name, level = "steady_current", "uuv"

    def reset(self, p, rng):
        super().reset(p, rng)
        self.dir0 = _unit(p.get("direction_deg", 0.0), p.get("elevation_deg", 0.0))
        self.tidal_phase = rng.uniform(0, 2 * math.pi)
        tu = float(p.get("turbulence", 0.0))
        self.turb = SmoothNoise(rng, [tu, tu, 0.4 * tu], float(p.get("turbulence_tau", 2.0)))

    def _dir(self, t):
        rot = math.radians(float(self.p.get("tidal_rotation_deg_per_min", 0.0))) * t / 60.0
        c, s = math.cos(rot), math.sin(rot)
        d = self.dir0
        return np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]])

    def flow(self, t):
        T = max(float(self.p.get("tidal_period", 600.0)), 1.0)
        speed = float(self.p["speed"]) * (1 + float(self.p.get("tidal_amplitude", 0.0)) *
                                         math.sin(2 * math.pi * t / T + self.tidal_phase))
        u = speed * self._dir(t) + self.turb(t)
        self._stat_max("max_speed", np.linalg.norm(u))
        return u

    def flow_accel(self, t):
        return self.turb.rate(t)   # the tidal part is negligible over an episode


class InternalWaves(Disturbance):
    """Internal wave on a pycnocline:"""
    name, level = "internal_waves", "uuv"

    def reset(self, p, rng):
        super().reset(p, rng)
        self.phase = rng.uniform(0, 2 * math.pi)
        self.shear_dir = _unit(rng.uniform(0, 360))
        self.mgr.uses_local_density = True

    def interface(self, t):
        T = max(float(self.p["period"]), 1.0)
        return float(self.p["interface_height"]) + float(self.p["amplitude"]) * math.sin(2 * math.pi * t / T + self.phase)

    def substep(self, t, dt):
        mgr = self.mgr
        z = mgr.body_z()
        zi = self.interface(t)
        delta = max(float(self.p["thickness"]), 1e-3)
        s = np.tanh((zi - z) / delta)                       # +1 well below, -1 well above
        mgr.local_density += 0.5 * float(self.p["density_jump"]) * s
        mgr.extra_flow += np.outer(-0.5 * float(self.p["shear_speed"]) * s, self.shear_dir)
        self.stats["interface_z"] = zi


class OrbitalWaves(Disturbance):
    """Surface (Airy, deep-water) waves felt at the work depth:"""
    name, level = "orbital_waves", "uuv"

    def reset(self, p, rng):
        super().reset(p, rng)
        n = max(1, int(p.get("components", 3)))
        Tp = float(p["period"])
        self.T = Tp * rng.uniform(0.8, 1.25, size=n) if n > 1 else np.array([Tp])
        self.w = 2 * math.pi / self.T
        self.k = self.w ** 2 / G
        a_tot = float(p["height"]) / 2.0
        self.a = np.full(n, a_tot / math.sqrt(n))
        self.ph = rng.uniform(0, 2 * math.pi, size=n)
        spread = math.radians(float(p.get("direction_spread_deg", 15.0)))
        base_dir = math.radians(float(p.get("direction_deg", 0.0)))
        self.dirs = base_dir + rng.uniform(-spread, spread, size=n)
        self.depth = float(p["depth"])
        self.decay = np.exp(-self.k * self.depth)
        # operating limit: water-particle orbit at the work depth (what the vehicle has to ride out)
        r_max = float(p.get("max_orbit_radius", math.inf))
        r = float(np.sqrt(np.sum((self.a * self.decay) ** 2)))
        if r > r_max:
            self.a *= r_max / r
            self.stats["orbit_limited"] = 1
        self._stat_max("orbit_radius_m", float(np.sqrt(np.sum((self.a * self.decay) ** 2))))

    def _uw(self, t, deriv=False):
        amp = self.a * self.w * self.decay
        arg = self.w * t + self.ph
        if not deriv:
            h, v = amp * np.cos(arg), amp * np.sin(arg)
        else:
            h, v = -amp * self.w * np.sin(arg), amp * self.w * np.cos(arg)
        return np.array([np.sum(h * np.cos(self.dirs)), np.sum(h * np.sin(self.dirs)), np.sum(v)])

    def flow(self, t):
        u = self._uw(t)
        self._stat_max("max_orbital_speed", np.linalg.norm(u))
        return u

    def flow_accel(self, t):
        return self._uw(t, deriv=True)


class ThrusterWake(Disturbance):
    """Wash of the station-keeping thrusters reaching the workspace:"""
    name, level = "thruster_wake", "uuv"

    def reset(self, p, rng):
        super().reset(p, rng)
        u_ref = 1.0
        self.turb = SmoothNoise(rng, [u_ref] * 3, float(p.get("turbulence_tau", 0.4)))
        self.mean_dir = np.asarray(p.get("mean_direction", [0.0, 0.0, -1.0]), float)
        self.mean_dir /= max(np.linalg.norm(self.mean_dir), 1e-9)
        self.bodies = self.mgr.bodies_for(p.get("apply_to", ["arm", "object", "cables"]))

    def substep(self, t, dt):
        mgr = self.mgr
        bc = mgr.plugins["base_coupling"]
        thrust = bc.thrust_magnitude() if bc.active else float(self.p.get("idle_thrust", 40.0))
        n = max(int(self.p.get("n_thrusters", 4)), 1)
        disk = math.pi * (float(self.p.get("prop_diameter", 0.1)) / 2) ** 2
        u_jet = math.sqrt(2 * thrust / n / (max(mgr.rho, 1.0) * disk))
        u_ws = float(self.p["reach"]) * u_jet
        R = mgr.base_R()
        u = u_ws * (float(self.p.get("mean_fraction", 0.3)) * (R @ self.mean_dir) +
                    float(self.p["turbulence_intensity"]) * self.turb(t))
        u = clip_norm(u, float(self.p.get("max_wash_speed", math.inf)))
        mgr.extra_flow[self.bodies] += u
        self._stat_max("max_wake_speed", np.linalg.norm(u))


class ControlJitter(Disturbance):
    """Imperfect station keeping:"""
    name, level = "control_jitter", "uuv"


class MassShift(Disturbance):
    """Internal mass shifts (ballast fluids, moving components):"""
    name, level = "mass_shift", "uuv"

    def reset(self, p, rng):
        super().reset(p, rng)
        cg = float(p["cg_shift"])
        self.cg = SmoothNoise(rng, [cg, cg, 0.3 * cg], float(p.get("cg_period", 20.0)))
        self.t_ballast = rng.uniform(0.0, float(p.get("ballast_start_max", 15.0)))
        self.ballast = float(p["ballast_force"]) * rng.choice([-1.0, 1.0])

    def substep(self, t, dt):
        mgr = self.mgr
        if not mgr.plugins["base_coupling"].active:
            return
        b = mgr.p.base_bid
        R = mgr.base_R()
        m = mgr.p.m_phys[b]
        torque = np.cross(R @ self.cg(t), np.array([0.0, 0.0, -m * G]))
        ramp = np.clip((t - self.t_ballast) / max(float(self.p.get("ballast_time", 10.0)), 1e-3), 0.0, 1.0)
        mgr.xfrc[b, 2] += self.ballast * ramp
        mgr.xfrc[b, 3:] += torque
        self.stats["ballast_N"] = self.ballast * ramp


# arm level
class LinkHydrodynamics(Disturbance):
    """Drag and lift on every arm/gripper link (MuJoCo ellipsoid fluid model, relative to the local flow) and Morison
    inertia forces in accelerating flow."""
    name, level = "link_hydrodynamics", "arm"
    group = "arm"

    def reset(self, p, rng):
        super().reset(p, rng)
        self.mgr.set_fluid(self.group, float(p.get("drag_scale", 1.0)), float(p.get("lift_scale", 1.0)))



class VortexShedding(Disturbance):
    """Vortex-induced vibration:"""
    name, level = "vortex_shedding", "arm"

    def reset(self, p, rng):
        super().reset(p, rng)
        mgr = self.mgr
        m = mgr.p.model
        groups = p.get("apply_to", ["arm", "cables"])
        bodies = set(mgr.bodies_for(groups))
        G_ = mujoco.mjtGeom
        self.gids = np.array([g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in bodies
                              and int(m.geom_type[g]) in (G_.mjGEOM_CAPSULE, G_.mjGEOM_CYLINDER)
                              and (m.geom_contype[g] or m.geom_conaffinity[g])], dtype=int)
        self.D = 2 * m.geom_size[self.gids, 0]
        self.L = 2 * m.geom_size[self.gids, 1]
        self.bid = m.geom_bodyid[self.gids].astype(int)
        self.phase = rng.uniform(0, 2 * math.pi, size=len(self.gids))

    def substep(self, t, dt):
        if len(self.gids) == 0:
            return
        mgr, d = self.mgr, self.mgr.p.data
        pos = d.geom_xpos[self.gids]
        axis = d.geom_xmat[self.gids].reshape(-1, 3, 3)[:, :, 2]
        v = mgr.point_velocity(self.bid, pos)
        u = mgr.wind + mgr.extra_flow[self.bid] - v
        u_perp = u - np.sum(u * axis, axis=1)[:, None] * axis
        U = np.linalg.norm(u_perp, axis=1)
        St, CL = float(self.p.get("strouhal", 0.2)), float(self.p["lift_coeff"])
        f = St * U / self.D
        self.phase += 2 * math.pi * f * dt
        n = np.cross(axis, u_perp)
        nn = np.linalg.norm(n, axis=1)
        ok = (U > float(self.p.get("min_speed", 0.02))) & (nn > 1e-9)
        n[ok] /= nn[ok, None]
        rho = mgr.rho
        F = (0.5 * rho * CL * self.D * self.L * U ** 2 * np.sin(self.phase))[:, None] * n
        F[~ok] = 0.0
        mgr.add_point_forces(self.bid, pos, F)
        if ok.any():
            self._stat_max("max_lift_N", np.max(np.linalg.norm(F, axis=1)))
            self._stat_max("max_freq_Hz", np.max(f[ok]))


class BaseCoupling(Disturbance):
    """The arm sits on a FLOATING vehicle:"""
    name, level = "base_coupling", "arm"

    def __init__(self, mgr):
        super().__init__(mgr)
        self.thrust = np.zeros(6)
        self.cmd = np.zeros(6)

    def reset(self, p, rng):
        super().reset(p, rng)
        mgr = self.mgr
        P = mgr.p
        m = P.model
        b = P.base_bid
        self.m = float(P.m_phys[b])
        self.Ib = np.array(P.inertia_phys[b])
        self.MA = self.m * np.asarray(p.get("added_mass_ratio", [0.6, 0.9, 1.2]), float)
        self.IA = self.Ib * np.asarray(p.get("added_inertia_ratio", [1.0, 1.0, 0.8]), float)
        # added mass as armature of surge/sway/heave/yaw/pitch/roll (inertia without weight)
        m.dof_armature[P.base_dadr] = [self.MA[0], self.MA[1], self.MA[2], self.IA[2], self.IA[1], self.IA[0]]
        m.eq_active0[mgr.weld_id] = 0
        P.data.eq_active[mgr.weld_id] = 0
        hs = np.asarray(P.meta["config"]["robot"]["uuv_hull"]["size"], float) * 2
        self.area = np.array([hs[1] * hs[2], hs[0] * hs[2], hs[0] * hs[1]])
        self.cd = np.asarray(p.get("hull_cd", [1.0, 1.1, 1.2]), float)
        self.cp = np.asarray(p.get("cp_offset", [0.05, 0.0, 0.08]), float)
        self.gm = float(p.get("metacentric_height", 0.03))
        self.rot_damp = float(p.get("rot_damping", 20.0))
        w, z = float(p["sk_bandwidth"]), float(p.get("sk_damping", 1.0))
        Mt = self.m + self.MA
        It = self.Ib + self.IA
        self.kp = np.r_[Mt * w * w, It * w * w]
        self.kd = np.r_[2 * z * Mt * w, 2 * z * It * w]
        self.ki = self.kp * float(p.get("sk_integral", 0.3))
        self.fmax = float(p.get("max_force", 300.0))
        self.tmax = float(p.get("max_torque", 80.0))
        jit = mgr.plugins["control_jitter"]
        self.jit = jit.p if jit.active else {}
        self.lag = float(self.jit.get("thruster_lag", p.get("thruster_lag", 0.1)))
        self.update_dt = 1.0 / float(self.jit.get("update_hz", p.get("update_hz", 50.0)))
        self.nav_bias = np.zeros(6)
        self.integ = np.zeros(6)
        self.thrust[:] = 0.0
        self.cmd[:] = 0.0
        self.next_update = -1e9

    def thrust_magnitude(self) -> float:
        return float(np.linalg.norm(self.thrust[:3]) + np.linalg.norm(self.thrust[3:]) / 0.3)

    def _nav(self, rng, dt):
        """Navigation solution (INS/DVL): truth + white noise + random-walk bias (control_jitter)."""
        P = self.mgr.p
        pos, R = P.base_pose()
        v, w = self.mgr.base_velocity()
        if not self.jit:
            return pos, R, v, w
        sp, sa = float(self.jit.get("nav_pos_noise", 0.0)), math.radians(float(self.jit.get("nav_att_noise_deg", 0.0)))
        self.nav_bias += rng.normal(0, 1, 6) * math.sqrt(max(dt, 1e-6)) * np.r_[
            [float(self.jit.get("nav_bias_walk", 0.0))] * 3, [math.radians(float(self.jit.get("nav_bias_walk_deg", 0.0)))] * 3]
        pos = pos + self.nav_bias[:3] + rng.normal(0, sp, 3)
        R = exp_so3(self.nav_bias[3:] + rng.normal(0, sa, 3)) @ R
        return pos, R, v, w

    def control(self, t, dt):
        if t + 1e-12 < self.next_update:
            return
        self.next_update = t + self.update_dt
        mgr = self.mgr
        P = mgr.p
        d = P.data
        pos, R, v, w = self._nav(mgr.rng, self.update_dt)
        sp_p = d.mocap_pos[P.base_mid].copy()
        sp_R = quat_to_mat(d.mocap_quat[P.base_mid])
        # errors of the vehicle CoM / frame in body axes
        com = pos + R @ P.base_hinge_c
        sp_com = sp_p + sp_R @ P.base_hinge_c
        e = np.r_[R.T @ (sp_com - com), R.T @ log_so3(sp_R @ R.T)]
        vel = np.r_[R.T @ v, R.T @ w]
        # integral action limited to half of the thruster authority (anti wind-up in physical units)
        lim = 0.5 * np.r_[[self.fmax] * 3, [self.tmax] * 3] / np.maximum(self.ki, 1e-9)
        self.integ = np.clip(self.integ + e * self.update_dt, -lim, lim)
        u = self.kp * e - self.kd * vel + self.ki * self.integ
        # roll/pitch: hydrostatics does most of the work, thrusters add damping
        u[:3] = np.clip(u[:3], -self.fmax, self.fmax)
        u[3:] = np.clip(u[3:], -self.tmax, self.tmax)
        if self.jit:
            db, q = float(self.jit.get("deadband", 0.0)), float(self.jit.get("quantization", 0.0))
            u[:3] = np.where(np.abs(u[:3]) < db, 0.0, u[:3])
            if q > 0:
                u[:3] = np.round(u[:3] / q) * q
        self.cmd = np.r_[R @ u[:3], R @ u[3:]]          # world frame wrench command

    def substep(self, t, dt):
        mgr = self.mgr
        P = mgr.p
        b = P.base_bid
        a = dt / max(self.lag, dt)
        self.thrust += a * (self.cmd - self.thrust)      # thruster dynamics (first order)
        pos, R = P.base_pose()
        com = P.data.xipos[b]
        v, w = mgr.base_velocity()
        rho = mgr.rho
        # hull drag at the centre of pressure, relative to the local water velocity
        u_water = mgr.wind + mgr.extra_flow[b]
        cp_w = com + R @ self.cp
        v_cp = v + np.cross(w, cp_w - com)
        vr = R.T @ (v_cp - u_water)
        Fd_b = -0.5 * rho * self.cd * self.area * np.abs(vr) * vr - 5.0 * vr
        Fd = R @ Fd_b
        tau = np.cross(cp_w - com, Fd)
        wb = R.T @ w
        tau += R @ (-self.rot_damp * wb - 2.0 * self.rot_damp * np.abs(wb) * wb)
        # hydrostatic restoring moment: buoyancy acts at the centre of buoyancy GM above the CoG
        B = rho * P.body_volume[b] * G
        tau += np.cross(R @ np.array([0.0, 0.0, self.gm]), np.array([0.0, 0.0, B]))
        # Morison inertia of the hull in accelerating flow (Froude-Krylov + per-axis added mass)
        acc = mgr.flow_acc
        F_in = rho * P.body_volume[b] * acc + R @ (self.MA * (R.T @ acc))
        mgr.xfrc[b, :3] += Fd + F_in + self.thrust[:3]
        mgr.xfrc[b, 3:] += tau + self.thrust[3:]
        sp = P.data.mocap_pos[P.base_mid]
        self._stat_max("max_excursion_m", np.linalg.norm(pos - sp))
        self._stat_max("max_thrust_N", np.linalg.norm(self.thrust[:3]))


class AddedMass(Disturbance):
    """Hydrodynamic inertia:"""
    name, level = "added_mass", "arm"

    def reset(self, p, rng):
        super().reset(p, rng)
        mgr = self.mgr
        P = mgr.p
        add = np.zeros(P.model.nbody)
        for grp, key in (("arm", "ca_arm"), ("object", "ca_object"), ("cables", "ca_cables")):
            if grp in p.get("apply_to", ["arm", "object", "cables"]):
                bids = mgr.bodies_for([grp])
                add[bids] = float(p.get(key, 1.0)) * mgr.rho * P.body_volume[bids]
        P.set_added_mass(add)
        mgr.added = add


class Turbidity(Disturbance):
    """Suspended sediment:"""
    name, level = "turbidity", "arm"

    def reset(self, p, rng):
        super().reset(p, rng)
        m = self.mgr.p.model
        c = float(p["attenuation"])
        m.vis.map.fogstart = float(self.mgr.nominal_vis[0]) / (1 + 2 * c)
        m.vis.map.fogend = float(self.mgr.nominal_vis[1]) / (1 + 2 * c)

    def detect_prob(self, dist):
        return math.exp(-float(self.p["attenuation"]) * max(0.0, dist - float(self.p.get("clear_range", 0.2))))

    def corrupt_pose(self, T_wo: np.ndarray, dist: float, rng) -> np.ndarray | None:
        if rng.random() > self.detect_prob(dist):
            self.stats["dropped"] = self.stats.get("dropped", 0) + 1
            return None
        T = T_wo.copy()
        sp = float(self.p.get("pos_noise_per_m", 0.004)) * dist
        sr = math.radians(float(self.p.get("rot_noise_deg_per_m", 0.6))) * dist
        if rng.random() < float(self.p.get("outlier_rate", 0.0)):
            sp, sr = sp * 15, sr * 10          # backscatter: a bright speckle mistaken for a feature
            self.stats["outliers"] = self.stats.get("outliers", 0) + 1
        T[:3, 3] += rng.normal(0, sp, 3)
        T[:3, :3] = exp_so3(rng.normal(0, sr, 3)) @ T[:3, :3]
        return T

    def degrade_labels(self, labels, cam_pos_world, rng):
        """Camera modes:"""
        for lab in labels.objects.values():
            keep = rng.random(len(lab.keypoints_depth)) < np.exp(
                -float(self.p["attenuation"]) * np.maximum(0.0, lab.keypoints_depth - float(self.p.get("clear_range", 0.2))))
            dropped = int((lab.keypoints_visible & ~keep).sum())
            if dropped:
                self.stats["dropped_kp"] = self.stats.get("dropped_kp", 0) + dropped
            lab.keypoints_visible = lab.keypoints_visible & keep
            lab.keypoints_px = lab.keypoints_px + rng.normal(0, float(self.p.get("extra_pixel_noise", 0.5)),
                                                             lab.keypoints_px.shape) * lab.keypoints_visible[:, None]
            if lab.keypoints_visible.any() and rng.random() < float(self.p.get("outlier_rate", 0.0)):
                lab.keypoints_px = lab.keypoints_px + rng.normal(0, 15.0, 2) + rng.normal(0, 4.0, lab.keypoints_px.shape)
                self.stats["outliers"] = self.stats.get("outliers", 0) + 1
            vis = lab.keypoints_visible
            lab.bbox_px = [*lab.keypoints_px[vis].min(axis=0), *lab.keypoints_px[vis].max(axis=0)] if vis.any() else None
            lab.visible_fraction = float(vis.mean())
        return labels


# object level
class ObjectHydrodynamics(LinkHydrodynamics):
    """Drag/lift and Morison inertia on the connector and the cables (sway, rotation, slip before or during the grip).
    Off = the payload feels no hydrodynamic force."""
    name, level = "object_hydrodynamics", "object"
    group = "payload"


class WakeInterference(Disturbance):
    """Water pushed by the moving gripper/arm reaches the unsecured object:"""
    name, level = "wake_interference", "object"

    def reset(self, p, rng):
        super().reset(p, rng)
        self.bodies = self.mgr.bodies_for(p.get("apply_to", ["object"]))

    def substep(self, t, dt):
        mgr = self.mgr
        P = mgr.p
        tcp = P.data.site_xpos[P.tcp_sid]
        v_tcp = mgr.point_velocity(np.array([P.gripper_bid]), tcp[None, :])[0]
        R0 = float(self.p.get("radius", 0.06))
        for b in self.bodies:
            dvec = P.data.xipos[b] - tcp
            dist = max(float(np.linalg.norm(dvec)), R0)
            u = float(self.p["coefficient"]) * v_tcp * (R0 / dist) ** 3
            mgr.extra_flow[b] += u
            self._stat_max("max_wash_speed", np.linalg.norm(u))


class ObjectBuoyancy(Disturbance):
    """Net buoyancy of the payload different from the design:"""
    name, level = "object_buoyancy", "object"

    def reset(self, p, rng):
        super().reset(p, rng)
        mgr = self.mgr
        P = mgr.p
        rho = max(mgr.rho, 1.0)
        sev = float(p.get("_severity", 1.0))      # scales the deviation from the design buoyancy
        c = P.connector_bid
        if c >= 0:
            f_design = (rho * P.volume_nominal[c] - P.m_phys[c]) * G
            f = f_design + sev * (float(p["connector_net_force"]) - f_design)
            P.body_volume[c] = (f + P.m_phys[c] * G) / (rho * G)
        cab = mgr.bodies_for(["cables_target"])
        cab = cab[P.body_volume[cab] > 0]          # clamp / gland bodies without volume keep their mass
        if len(cab):
            vols = P.body_volume[cab]
            dens_design = P.m_phys_nominal[cab] / vols
            dens = dens_design + sev * (float(p["cable_density"]) - dens_design)
            P.set_physical_mass(cab, dens * vols)
        P.update_gravcomp()


class SqueezeFilm(Disturbance):
    """Water squeezed out between an approaching pad and the object:"""
    name, level = "squeeze_film", "object"

    def reset(self, p, rng):
        super().reset(p, rng)
        P = self.mgr.p
        m = P.model
        self.pads = [P.pad_left_gid, P.pad_right_gid]
        self.fdofs = [int(m.jnt_dofadr[j]) for j in P.finger_jids]
        self.housing = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "connector_housing")
        hp = P.meta["robot"]["pad_half"]
        hh = P.meta["connector"]["housing_half"]
        area = (2 * min(hp[0], hh[0])) * (2 * min(hp[2], hh[2]))
        self.R4 = (area / math.pi) ** 2
        self.prev_h = [None, None]
        self.fromto = np.zeros(6)

    def substep(self, t, dt):
        mgr = self.mgr
        P = mgr.p
        m, d = P.model, P.data
        if self.housing < 0:
            return
        mu = float(self.p.get("viscosity", 1.1e-3))
        hmax, hmin = float(self.p.get("gap_max", 0.004)), float(self.p.get("gap_min", 5e-5))
        for i, (g, dof) in enumerate(zip(self.pads, self.fdofs)):
            h = mujoco.mj_geomDistance(m, d, g, self.housing, hmax, self.fromto)
            base = mgr.nominal_damping[dof]
            if h >= hmax or h <= 0:
                m.dof_damping[dof] = base
                self.prev_h[i] = None
                continue
            hh = max(h, hmin)
            c = 3 * math.pi * mu * self.R4 / (2 * hh ** 3)        # [N s/m] along the gap
            # the gap closes with the finger joint velocity (object at rest) -> joint damping c
            m.dof_damping[dof] = base + c
            if self.prev_h[i] is not None:
                hdot = (h - self.prev_h[i]) / dt
                if hdot < 0:
                    n = self.fromto[3:] - self.fromto[:3]
                    nn = np.linalg.norm(n)
                    if nn > 1e-9:
                        F = min(c * (-hdot), float(self.p.get("max_force", 20.0))) * n / nn
                        mgr.add_point_forces(np.array([P.connector_bid]), self.fromto[None, 3:], F[None, :])
                        self._stat_max("max_force_N", np.linalg.norm(F))
            self.prev_h[i] = h


class WetFriction(Disturbance):
    """Hydrodynamic lubrication:"""
    name, level = "wet_friction", "object"

    def reset(self, p, rng):
        super().reset(p, rng)
        P = self.mgr.p
        self.pads = [P.pad_left_gid, P.pad_right_gid]
        self.mu_dry = self.mgr.nominal_friction[self.pads, 0].copy()
        self.t_contact = [None, None]

    def control(self, t, dt):
        P = self.mgr.p
        m, d = P.model, P.data
        touching = [False, False]
        for i in range(d.ncon):
            c = d.contact[i]
            for k, g in enumerate(self.pads):
                if (c.geom1 == g and c.geom2 in P.connector_gids) or (c.geom2 == g and c.geom1 in P.connector_gids):
                    touching[k] = True
        wet = float(self.p["wet_factor"])
        tau = max(float(self.p["film_time"]), 1e-3)
        for k, g in enumerate(self.pads):
            if touching[k]:
                if self.t_contact[k] is None:
                    self.t_contact[k] = t
                frac = 1.0 - math.exp(-(t - self.t_contact[k]) / tau)
            else:
                self.t_contact[k] = None
                frac = 0.0
            m.geom_friction[g, 0] = self.mu_dry[k] * (wet + (1 - wet) * frac)
            if touching[k]:
                self.stats["min_pad_mu_in_contact"] = min(self.stats.get("min_pad_mu_in_contact", 9.0),
                                                          float(m.geom_friction[g, 0]))


PLUGINS = {cls.name: cls for cls in (
    SteadyCurrent, InternalWaves, OrbitalWaves, ThrusterWake, ControlJitter, MassShift,
    LinkHydrodynamics, VortexShedding, BaseCoupling, AddedMass, Turbidity,
    ObjectHydrodynamics, WakeInterference, ObjectBuoyancy, SqueezeFilm, WetFriction)}
# control_jitter must be reset before base_coupling reads it; added_mass before object_buoyancy uses volumes
ORDER = ["control_jitter", "steady_current", "internal_waves", "orbital_waves", "added_mass", "object_buoyancy",
         "base_coupling", "thruster_wake", "mass_shift", "link_hydrodynamics", "object_hydrodynamics",
         "vortex_shedding", "wake_interference", "squeeze_film", "wet_friction", "turbidity"]
assert set(ORDER) == set(PLUGINS) == set(ALL)


# manager
class DisturbanceManager:
    def __init__(self, physics, cfg: dict | None = None, enabled: str | dict | None = None,
                 severity: float | dict | None = None):
        self.p = physics
        self.cfg = cfg if cfg is not None else load_disturbance_config()
        self.configure(enabled, severity)
        self.pre_roll = float(self.cfg.get("pre_roll", 3.0))
        self.plugins = {n: PLUGINS[n](self) for n in ORDER}
        m = physics.model
        self.weld_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "uuv_station_keeping")
        # nominal model values restored at every reset
        self.nominal_fluid = m.geom_fluid.copy()
        self.nominal_friction = m.geom_friction.copy()
        self.nominal_damping = m.dof_damping.copy()
        self.nominal_armature = m.dof_armature.copy()
        self.nominal_eq_solref = m.eq_solref.copy()
        self.nominal_vis = (float(m.vis.map.fogstart), float(m.vis.map.fogend))
        self._groups()
        self.rng = np.random.default_rng(0)

    def configure(self, enabled: str | dict | None = None, severity: float | dict | None = None):
        """Choose the active plug-ins and the severity factor; takes effect at the next reset()."""
        self.severity = resolve_severity(severity, float(self.cfg.get("severity", 1.0)))
        if isinstance(enabled, dict):
            self.enabled = {n: bool(enabled.get(n, False)) for n in ALL}
        else:
            self.enabled = resolve_enabled(self.cfg.get("enabled", {}), enabled, self.cfg.get("out_of_scope") or ())
        self.notes = []
        for n in ("control_jitter", "mass_shift"):      # meaningless on a rigidly held base
            if self.enabled[n] and not self.enabled["base_coupling"]:
                self.enabled["base_coupling"] = True
                self.notes.append(f"{n} needs a floating vehicle -> base_coupling switched on")

    # body groups / helpers
    def _groups(self):
        P, m = self.p, self.p.model
        arm = [b for b in P.arm_bodies]
        cab_all = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for c in P.meta["cables"] for b in c["bodies"]]
        tgt = next((c for c in P.meta["cables"] if c["name"] == P.meta.get("target_cable")), None)
        cab_tgt = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in (tgt["bodies"] if tgt else [])]
        obj = [P.connector_bid] if P.connector_bid >= 0 else []
        self.group_bodies = {"arm": np.array(arm, int), "object": np.array(obj, int), "cables": np.array(cab_all, int),
                             "cables_target": np.array(cab_tgt, int), "payload": np.array(obj + cab_all, int)}
        # geoms per group for the MuJoCo fluid coefficients
        self.group_geoms = {}
        for gname in ("arm", "payload"):
            bs = set(self.group_bodies[gname].tolist())
            self.group_geoms[gname] = np.array([g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in bs
                                                and m.geom_fluid[g, 0] > 0], int)
        # mean projected area (Cauchy: S/4 for convex shapes) per body, for explicit extra-flow drag
        area = np.zeros(m.nbody)
        for g in range(m.ngeom):
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            s, t = m.geom_size[g], int(m.geom_type[g])
            Gt = mujoco.mjtGeom
            if t == Gt.mjGEOM_BOX:
                S = 8 * (s[0] * s[1] + s[1] * s[2] + s[0] * s[2])
            elif t in (Gt.mjGEOM_CAPSULE, Gt.mjGEOM_CYLINDER):
                S = 2 * math.pi * s[0] * 2 * s[1] + (4 if t == Gt.mjGEOM_CAPSULE else 2) * math.pi * s[0] ** 2
            elif t == Gt.mjGEOM_SPHERE:
                S = 4 * math.pi * s[0] ** 2
            elif t == Gt.mjGEOM_ELLIPSOID:
                S = 4 * math.pi * ((s[0] * s[1]) ** 1.6 / 3 + (s[0] * s[2]) ** 1.6 / 3 + (s[1] * s[2]) ** 1.6 / 3) ** (1 / 1.6)
            else:
                S = 0.0
            area[int(m.geom_bodyid[g])] += S / 4
        self.body_area = area

    def bodies_for(self, groups) -> np.ndarray:
        out = []
        for g in groups:
            out += self.group_bodies.get(g, np.array([], int)).tolist()
        return np.array(sorted(set(out)), int)

    def body_z(self) -> np.ndarray:
        return self.p.data.xipos[:, 2]

    def base_R(self) -> np.ndarray:
        return self.p.data.xmat[self.p.base_bid].reshape(3, 3)

    def point_velocity(self, bids: np.ndarray, pts: np.ndarray) -> np.ndarray:
        d, m = self.p.data, self.p.model
        cv = d.cvel[bids]
        c = d.subtree_com[m.body_rootid[bids]]
        return cv[:, 3:] + np.cross(cv[:, :3], pts - c)

    def base_velocity(self):
        b = self.p.base_bid
        v = self.point_velocity(np.array([b]), self.p.data.xipos[b][None, :])[0]
        return v, self.p.data.cvel[b, :3].copy()

    def add_point_forces(self, bids, pts, F):
        """Accumulate world forces F applied at world points pts on bodies bids (as wrench at the CoM)."""
        d = self.p.data
        tq = np.cross(pts - d.xipos[bids], F)
        np.add.at(self.xfrc, bids, np.hstack([F, tq]))

    def set_fluid(self, group: str, drag: float, lift: float):
        g = self.group_geoms.get(group, np.array([], int))
        f = self.p.model.geom_fluid
        f[g, :] = self.nominal_fluid[g, :]
        f[g, 1:4] *= drag          # blunt, slender, angular drag
        f[g, 4:6] *= lift          # Kutta lift, Magnus lift
        self.fluid_on.add(group)

    # lifecycle
    def any_enabled(self) -> bool:
        return any(self.enabled.values())

    def reset(self, rng: np.random.Generator, profile: str = "nominal"):
        """Restore the clean model, then apply every enabled plug-in with parameters of `profile`."""
        P, m = self.p, self.p.model
        self.rng = rng
        P.reset_mass_model()
        P.update_gravcomp()
        m.geom_fluid[:] = self.nominal_fluid
        m.geom_friction[:] = self.nominal_friction
        m.dof_damping[:] = self.nominal_damping
        m.dof_armature[:] = self.nominal_armature
        m.eq_solref[:] = self.nominal_eq_solref
        m.vis.map.fogstart, m.vis.map.fogend = self.nominal_vis
        self.rho = float(m.opt.density)
        self.base_wind = m.opt.wind.copy()
        self.fluid_on: set = set()
        self.added = np.zeros(m.nbody)
        self.uses_local_density = False
        # clean reference: no hydrodynamic forces on links / payload, rigidly held base
        for grp in ("arm", "payload"):
            m.geom_fluid[self.group_geoms[grp], 1:] = 0.0
        hull = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == P.base_bid and m.geom_fluid[g, 0] > 0]
        m.geom_fluid[hull, 1:] = 0.0          # hull hydrodynamics come from base_coupling only
        if self.weld_id >= 0:
            m.eq_active0[self.weld_id] = 1
            P.data.eq_active[self.weld_id] = 1
            m.eq_solref[self.weld_id] = [2 * m.opt.timestep, 1.0]   # rigid
        self.params = {}
        for n in ORDER:
            pl = self.plugins[n]
            pl.active = self.enabled[n]
            pl.stats = {}
            pl.p = {}
        for n in ORDER:
            pl = self.plugins[n]
            if not pl.active:
                continue
            spec = (self.cfg.get("plugins", {}).get(n) or {})
            sev = self.severity[n]
            prof_n = profile
            var = self.cfg.get("variable")
            if var is not None and n not in var:
                # not a variable disturbance: always its nominal parameters, never scaled by the severity
                prof_n, sev = "nominal", 1.0
            env = self.cfg.get("vehicle_envelope") or {}
            if self.plugins[n].level == "uuv" and env.get("max_severity") is not None:
                sev = min(sev, float(env["max_severity"]))      # vehicle disturbances saturate here
            prm = apply_severity(n, sample_params(spec.get(prof_n) or spec.get("nominal") or {}, rng), sev)
            prm = apply_vehicle_envelope(n, prm, self.cfg.get("vehicle_envelope"))
            self.params[n] = prm
            pl.reset(prm, rng)
        if not self.plugins["base_coupling"].active:
            m.dof_armature[P.base_dadr] = 0.0
        # An ambient flow acts on everything in the water: groups whose hydrodynamics plug-in is off still
        # get (relative-velocity) drag from MuJoCo's fluid model, without lift and with nominal coefficients.
        flows = any(self.plugins[n].active for n in ("steady_current", "orbital_waves"))
        self.flow_bodies = self.bodies_for(["arm", "payload"]) if flows else None
        if flows:
            for grp in ("arm", "payload"):
                if grp not in self.fluid_on:
                    g = self.group_geoms[grp]
                    m.geom_fluid[g, :] = self.nominal_fluid[g, :]
                    m.geom_fluid[g, 4:6] = 0.0
        self.xfrc = np.zeros((m.nbody, 6))
        self.extra_flow = np.zeros((m.nbody, 3))
        self.wind = m.opt.wind.copy()
        self.flow_acc = np.zeros(3)
        self.local_density = np.full(m.nbody, self.rho)

    def substep(self, t: float, dt: float):
        P = self.p
        m, d = P.model, P.data
        pls = [self.plugins[n] for n in ORDER if self.plugins[n].active]
        self.xfrc[:] = 0.0
        self.extra_flow[:] = 0.0
        self.wind = self.base_wind + sum((pl.flow(t) for pl in pls), np.zeros(3))
        self.flow_acc = sum((pl.flow_accel(t) for pl in pls), np.zeros(3))
        m.opt.wind[:] = self.wind
        if self.uses_local_density:
            self.local_density[:] = self.rho
        for pl in pls:
            pl.substep(t, dt)
        if self.uses_local_density:
            P.local_density = self.local_density
            P.update_gravcomp()
        # Inertia force of accelerating ambient flow on submerged arm / payload bodies (Froude-Krylov
        # rho V a + added mass m_a a); the hull's is computed by base_coupling with per-axis added mass.
        if self.flow_bodies is not None and np.any(self.flow_acc):
            fb = self.flow_bodies
            mass_w = self.rho * P.body_volume[fb] + self.added[fb]
            self.xfrc[fb, :3] += mass_w[:, None] * self.flow_acc[None, :]
        # explicit quadratic drag for local extra flows (wake, wash, shear layer)
        hit = np.nonzero(np.any(self.extra_flow != 0, axis=1))[0]
        hit = hit[(hit != P.base_bid) & (self.body_area[hit] > 0)]
        if len(hit):
            v = self.point_velocity(hit, d.xipos[hit])
            w = self.wind[None, :] - v
            we = w + self.extra_flow[hit]
            cd = 1.0
            F = 0.5 * self.rho * cd * self.body_area[hit, None] * (np.linalg.norm(we, axis=1)[:, None] * we -
                                                                    np.linalg.norm(w, axis=1)[:, None] * w)
            # explicit drag on light bodies (cable segments, ~10 g) must not change their relative velocity by
            # more than the local extra flow within one step, otherwise the integration rings and diverges
            m_eff = P.model.body_mass[hit] + self.added[hit]
            f_max = 0.5 * m_eff * np.linalg.norm(self.extra_flow[hit], axis=1) / max(P.model.opt.timestep, 1e-6)
            fn = np.linalg.norm(F, axis=1)
            F *= np.minimum(1.0, f_max / np.maximum(fn, 1e-12))[:, None]
            self.xfrc[hit, :3] += F
        d.xfrc_applied[:] = self.xfrc

    def control(self, t: float, dt: float):
        for n in ORDER:
            pl = self.plugins[n]
            if pl.active:
                pl.control(t, dt)

    # perception hooks
    def corrupt_pose(self, T_wo: np.ndarray, dist: float, rng) -> np.ndarray | None:
        tb = self.plugins["turbidity"]
        return tb.corrupt_pose(T_wo, dist, rng) if tb.active else T_wo

    def degrade_labels(self, labels, cam_pos_world, rng):
        tb = self.plugins["turbidity"]
        return tb.degrade_labels(labels, cam_pos_world, rng) if tb.active else labels

    def info(self) -> dict:
        out = {"enabled": [n for n in ALL if self.enabled[n]]}          # taxonomy order (ORDER = execution order)
        if self.notes:
            out["notes"] = list(self.notes)
        sev = sorted({self.severity[n] for n in out["enabled"]})
        if sev and sev != [1.0]:
            out["severity"] = sev[0] if len(sev) == 1 else {n: self.severity[n] for n in out["enabled"]}
        for n in ORDER:
            pl = self.plugins[n]
            if pl.active and pl.stats:
                for k, v in pl.stats.items():
                    out[f"{n}.{k}"] = v
        return out
