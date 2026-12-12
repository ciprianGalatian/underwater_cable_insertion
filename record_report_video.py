#!/usr/bin/env python3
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

"""Video for the report (appendix C): the modelled disturbances, then the baseline against the residual policy.

Part 1, introduction: every modelled disturbance alone, on the reference scene, with the baseline doing the task.
  Blue arrows show the water velocity, orange arrows the forces that the disturbances put on the bodies.
  Disturbances that only act through the vehicle (thruster wake, control jitter, mass shift) are shown with the
  floating vehicle switched on, otherwise they would do nothing while the vehicle is docked. Played at 2x speed.
Part 2: for every test condition of the report, the baseline and the residual policy play the same test episode
  side by side. The episode is chosen by a fixed rule from outputs/evaluation/<model name>/episodes.csv (excluded test
  layouts left out):
  - if the success rates of the two controllers in that condition differ by 10 points or more: the first test
    episode (lowest seed) in which the controller with the higher rate succeeds and the other fails;
  - otherwise: the first test episode in which both have the same outcome.
Highlights (between the two parts, and also saved alone as highlights.mp4): two selected episodes of the trained
  current in which the difference is easy to see, labelled as selected in the video:
  - the first test episode in which the baseline drops the connector before the insertion and the residual succeeds;
  - the test episode with the largest sideways error of the baseline at the start of the insertion among those in
    which the baseline ends with an unseated connector and the residual succeeds, with a close-up of the receptacle
    in slow motion (half speed) from the Align phase on.
Everything is recorded off-screen (no display needed) and joined into one video (H.264 if ffmpeg is installed).

    MUJOCO_GL=egl CABLE_TASK=config/task_rb_narrow.yaml python record_report_video.py --model models/Narrow1/best.zip --workers 8
    ... --only current,fast            only some test conditions (keys below), --no-intro / --no-tests to skip a part
    ... --intro-only steady_current    only some disturbances in the introduction
    ... --seed current=10007           force a test episode
    ... --no-highlights                leave out the two highlight episodes
    ... --fresh                        record again even if a clip is already there (otherwise finished clips are
                                       reused, so a second run after new evaluation results only re-composes)
If EGL does not work on the machine, use MUJOCO_GL=osmesa (slower).
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("EGL_LOG_LEVEL", "fatal")      # Mesa: no "failed to open /dev/dri/..." warnings per device

import argparse
import csv
import json
import shutil
import subprocess
import types
from pathlib import Path

import cv2
import numpy as np

from sim.config import ROOT
from sim.episodes import episode_row, make_env

# ---------------------------------------------------------------- part 2: test conditions of the report
# key, profile, disturbance set, title, note
CONDITIONS = [
    ("calm", "narrow", "none", "Calm water", "seen in training (25 % of the training episodes)"),
    ("current", "narrow", "steady_current", "Current 0.30-0.50 m/s", "the trained condition, on a new layout"),
    ("fast", "narrow_v58", "steady_current", "Current 0.55-0.60 m/s", "faster than any current seen in training"),
    ("gusts", "narrow_turb", "steady_current", "Current 0.30-0.50 m/s + gusts", "not seen in training"),
    ("waves", "narrow", "steady_current,orbital_waves", "Current 0.30-0.50 m/s + waves", "not seen in training"),
    ("place", "narrow_place", "steady_current", "Current + placement and hardware errors", "not seen in training"),
    ("ood", "narrow_ood", "steady_current", "Current + OOD placement and hardware errors", "not seen in training"),
    ("ood_hard", "narrow_ood_hard", "steady_current", "Current + OOD-hard placement and hardware errors",
     "not seen in training"),
    ("all", "narrow", "all", "Current + all other disturbances, floating vehicle", "not seen in training"),
]

# ---------------------------------------------------------------- part 1: the modelled disturbances
# plug-in, level, description; the steady current is shown with the trained speeds (profile narrow)
DISTURBANCES = [
    ("steady_current", "vehicle", "steady current with slow fluctuations (shown: 0.30-0.50 m/s, the trained range)"),
    ("internal_waves", "vehicle", "a density layer oscillating through the workspace"),
    ("orbital_waves", "vehicle", "orbital motion of surface waves at the working depth"),
    ("thruster_wake", "vehicle", "wash of the station-keeping thrusters reaching the arm, connector and cables"),
    ("control_jitter", "vehicle", "navigation noise, slow control update, thruster dead-band and lag"),
    ("mass_shift", "vehicle", "internal shift of the centre of gravity and ballast change of the vehicle"),
    ("link_hydrodynamics", "arm", "drag, lift and Morison inertia on the arm links"),
    ("vortex_shedding", "arm", "vortex-induced vibration of the links"),
    ("base_coupling", "arm", "the arm on a floating vehicle with thruster station keeping"),
    ("added_mass", "arm", "water accelerated together with the links and the payload"),
    ("turbidity", "arm", "murky water: pose-estimate keypoints fade, pixel noise, outliers"),
    ("object_hydrodynamics", "object", "drag, lift and Morison inertia on the connector and the cables"),
    ("wake_interference", "object", "water pushed by the moving gripper reaching the connector"),
    ("object_buoyancy", "object", "net buoyancy of the connector different from its design"),
    ("squeeze_film", "object", "water film squeezed between the gripper pads and the connector"),
    ("wet_friction", "object", "lower and less steady friction between the pads and the connector"),
]
NEEDS_FLOATING = {"thruster_wake", "control_jitter", "mass_shift"}

W, H = 1920, 1080          # output frame
CW, CH = 1280, 720         # recording of one controller
FONT = cv2.FONT_HERSHEY_SIMPLEX
BG = 22


# ---------------------------------------------------------------- results and policy
def model_name(path: str) -> str:
    p = Path(path)
    return p.parent.name if p.stem == "best" else f"{p.parent.name}_{p.stem}"


def load_results(name: str):
    """{(profile, set): {seed: {'classical': row, 'residual': row}}} without the excluded test layouts."""
    excl_f = ROOT / "config" / "layouts" / "test" / "excluded.json"
    excl = set(json.loads(excl_f.read_text())["excluded"]) if excl_f.exists() else set()
    out = {}
    with open(ROOT / "outputs" / "evaluation" / name / "episodes.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("layout", "") in excl:
                continue
            out.setdefault((r["profile"], r["set"]), {}).setdefault(int(r["seed"]), {})[r["controller"]] = r
    return out


def pick(eps: dict):
    """The rule of the docstring. Returns (seed, baseline rate, residual rate, n, rule text)."""
    both = {s: e for s, e in eps.items() if "classical" in e and "residual" in e}
    if not both:
        return None
    b = {s: int(e["classical"]["success"]) for s, e in both.items()}
    r = {s: int(e["residual"]["success"]) for s, e in both.items()}
    rb, rr = 100 * np.mean(list(b.values())), 100 * np.mean(list(r.values()))
    seeds = sorted(both)
    if rr - rb >= 10:
        want, rule = [s for s in seeds if r[s] and not b[s]], "residual succeeds, baseline fails"
    elif rb - rr >= 10:
        want, rule = [s for s in seeds if b[s] and not r[s]], "baseline succeeds, residual fails"
    else:
        want, rule = [s for s in seeds if b[s] == r[s]], "same outcome"
    return (want[0] if want else seeds[0]), rb, rr, len(seeds), rule


def pick_highlights(eps: dict):
    """The two highlight episodes of the docstring: (seed, rule) for 'lost' and 'misaligned' (None if none)."""
    def f(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return float("nan")
    both = {s: e for s, e in eps.items() if "classical" in e and "residual" in e and int(e["residual"]["success"])}
    lost = [s for s in sorted(both) if both[s]["classical"]["failure_reason"] == "connector_dropped"
            and not int(both[s]["classical"]["m_entered"])]
    mis = [(f(both[s]["classical"]["insert_lat_mm"]), s) for s in both
           if both[s]["classical"]["failure_reason"] == "done_but_not_seated"
           and not np.isnan(f(both[s]["classical"]["insert_lat_mm"]))]
    return ((lost[0], "first episode in which the baseline drops the connector before the insertion") if lost else None,
            (max(mis)[1], f"largest sideways error of the baseline at the start of the insertion ({max(mis)[0]:.1f} mm)")
            if mis else None)


def load_policy(model: str):
    """The actor exported by evaluate.py (outputs/evaluation/<name>/actor.npz), exported here if missing."""
    npz = ROOT / "outputs" / "evaluation" / model_name(model) / "actor.npz"
    if not npz.exists() or npz.stat().st_mtime < Path(model).stat().st_mtime:
        from stable_baselines3 import TD3
        from train import export_actor
        npz.parent.mkdir(parents=True, exist_ok=True)
        export_actor(TD3.load(model, device="cpu"), str(npz))
    from ars import load_policy as lp
    return lp(str(npz))


# ---------------------------------------------------------------- recording
def arrow(scn, p0, p1, rgba, width=0.006):
    import mujoco
    if scn.ngeom >= scn.maxgeom or np.linalg.norm(np.asarray(p1) - np.asarray(p0)) < 1e-4:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                        np.array(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width, np.asarray(p0, float), np.asarray(p1, float))
    scn.ngeom += 1


def draw_disturbances(inner, scn, look):
    """Blue: water velocity on a grid around the work site (0.1 m/s = 6 cm) and local extra flows at the bodies.
    Orange: forces of the disturbances on the bodies (length grows with the force and saturates)."""
    dist, d, p = inner.dist, inner.data, inner.physics
    wind = np.asarray(getattr(dist, "wind", np.zeros(3)), float)
    if np.linalg.norm(wind) > 0.005:
        for dx in (-0.35, 0.0, 0.35):
            for dy in (-0.35, 0.0, 0.35):
                p0 = look + np.array([dx, dy, 0.25])
                arrow(scn, p0, p0 + 0.6 * wind, (0.25, 0.6, 1.0, 0.9), 0.007)
    extra = getattr(dist, "extra_flow", None)
    if extra is not None:
        for b in np.nonzero(np.linalg.norm(extra, axis=1) > 0.005)[0]:
            arrow(scn, d.xipos[b], d.xipos[b] + 0.6 * extra[b], (0.3, 0.9, 1.0, 0.9), 0.004)
    f = d.xfrc_applied[:, :3]
    for b in np.nonzero(np.linalg.norm(f, axis=1) > 0.05)[0]:
        n = np.linalg.norm(f[b])
        ref = 300.0 if b == p.base_bid else 5.0
        L = 0.25 * np.tanh(n / ref)
        arrow(scn, d.xipos[b], d.xipos[b] + L * f[b] / n, (1.0, 0.5, 0.1, 0.95), 0.008 if b == p.base_bid else 0.004)


def zoom_view(inner, distance=0.45, elevation=-20.0):
    """Close-up of the receptacle from the side (perpendicular to the insertion axis), from the side away from the
    tray so that the tray does not hide the receptacle."""
    p, d = inner.physics, inner.data
    look = d.xpos[p.receptacle_bid].copy()
    ax = d.xmat[p.receptacle_bid].reshape(3, 3)[:, 0]
    a0 = np.degrees(np.arctan2(ax[1], ax[0]))
    best = None
    for az in (a0 + 90.0, a0 - 90.0):
        e, a = np.radians(elevation), np.radians(az)
        cam = look - distance * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        score = np.linalg.norm(cam[:2] - d.xpos[p.tray_bid][:2])
        if best is None or score > best[0]:
            best = (score, az)
    return look, distance, best[1], elevation


def set_camera(inner, distance=1.15, azimuth=215.0, elevation=-22.0, disturbances=False, fog=False, look=None):
    """Replace the recorder of the environment (sim/env.py, _record_frame) by the same recorder with a free camera on
    the middle between the tray and the receptacle (or on `look`), and optionally the disturbance arrows and fog."""
    import mujoco
    p, d = inner.physics, inner.data
    if look is None:
        look = 0.5 * (d.xpos[p.tray_bid] + d.xpos[p.receptacle_bid]) + np.array([0.0, 0.0, 0.08])

    def frame(self, t, phase, note):
        rec = self._rec
        if rec is None or t < rec["next_t"]:
            return
        rec["next_t"] = (t if rec["next_t"] < -1e8 else rec["next_t"]) + 1.0 / rec["fps"]
        r = self._renderer
        cam = mujoco.MjvCamera()
        cam.lookat[:] = look
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        r.update_scene(self.data, cam)
        if fog:
            r.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
        self._draw_perception(r.scene)
        if disturbances:
            draw_disturbances(self, r.scene, look)
        img = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
        texts = self._overlay(t, phase, note)
        fs, lh = 0.5, 19
        left, right = texts[0][2].split("\n"), texts[0][3].split("\n")
        rows = max(len(left), len(right))
        box = img[6:14 + rows * lh, 6:640].copy()
        img[6:14 + rows * lh, 6:640] = (0.45 * box).astype(img.dtype)
        for i in range(rows):
            y = 22 + i * lh
            if i < len(left):
                cv2.putText(img, left[i], (12, y), FONT, fs, (200, 200, 200), 1, cv2.LINE_AA)
            if i < len(right):
                cv2.putText(img, right[i], (200, y), FONT, fs, (255, 255, 255), 1, cv2.LINE_AA)
        status = texts[1][2]
        col = (90, 220, 90) if status == "SUCCESS" else ((80, 80, 255) if status.startswith("ENDED") else (255, 255, 255))
        cv2.putText(img, status, (12, img.shape[0] - 40), FONT, 0.9, col, 2, cv2.LINE_AA)
        rec["writer"].write(img)
        rec["frames"] += 1

    inner._record_frame = types.MethodType(frame, inner)


def record(job):
    """One episode, recorded. job: id, profile, set, seed, ctrl, model, path, fps, view, distance,
    scene ('reference' = the reference scene, otherwise the test layouts), arrows."""
    side = Path(job["path"]).with_suffix(".json")
    if not job.get("fresh") and Path(job["path"]).exists() and side.exists():
        d = json.loads(side.read_text())
        return job["id"], d["row"], d["current"]
    pol = load_policy(job["model"]) if job["ctrl"] == "residual" else None
    if job.get("scene") == "reference":
        env = make_env(None, None, randomization=job["profile"], residual=False, estimator=None,
                       disturbances=job["set"], render_mode="record")
    else:
        env = make_env(None, "test", randomization=job["profile"], residual=pol is not None, estimator=None,
                       disturbances=job["set"], max_loaded=1, render_mode="record")
    obs, info = env.reset(seed=job["seed"])
    inner = env.__dict__.get("env", env)               # the env of the layout of this seed
    cur = dict((inner.dist.params or {}).get("steady_current") or {})
    zoom = job.get("zoom", False)
    fps = 2 * job["fps"] if zoom else job["fps"]      # zoom: played at the normal rate = half speed
    if zoom:
        look, dist_, az, el = zoom_view(inner)
        set_camera(inner, dist_, az, el, look=look)
    elif job["view"] != "overview":
        set_camera(inner, job["distance"], disturbances=job.get("arrows", False),
                   fog="turbidity" in job["set"].split(","))
    started = False
    if not zoom:
        inner.start_recording(job["path"], fps=fps, size=(CW, CH))
        started = True
    while True:
        if not started and getattr(inner.controller, "phase", "") in ("ALIGN", "INSERT", "HOLD"):
            inner.start_recording(job["path"], fps=fps, size=(CW, CH))
            started = True
        a = np.zeros(env.action_space.shape) if pol is None else pol.predict(obs, deterministic=True)[0]
        obs, _, term, trunc, info = env.step(a)
        if term or trunc:
            break
    if not started:                                    # never reached Align: one picture of the end
        inner.start_recording(job["path"], fps=fps, size=(CW, CH))
    for k in range(1, int(1.5 * fps)):                 # hold the final picture (with the outcome) for 1.5 s
        inner._record_frame(inner.t + k / fps, None, None)
    inner.stop_recording()
    row = episode_row(job["seed"], info, env, job["ctrl"])
    env.close()
    cur = {k: float(v) for k, v in cur.items() if isinstance(v, (int, float))}
    side.write_text(json.dumps({"row": row, "current": cur}, default=float))
    return job["id"], row, cur


# ---------------------------------------------------------------- composing
def frames(path: Path, step: int = 1):
    cap = cv2.VideoCapture(str(path))
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield f
        i += 1
    cap.release()


def text(img, s, org, scale=0.9, col=(235, 235, 235), th=2):
    cv2.putText(img, s, org, FONT, scale, col, th, cv2.LINE_AA)


def card(writer, lines, fps, seconds=2.5):
    img = np.full((H, W, 3), BG, np.uint8)
    y = 470
    for s, scale, col, th in lines:
        text(img, s, (120, y), scale, col, th)
        y += int(70 * scale)
    for _ in range(int(seconds * fps)):
        writer.write(img)


def outcome(row):
    return ("SUCCESS", (90, 220, 90)) if int(row["success"]) else (f"FAILED: {row['failure_reason']}", (90, 90, 255))


def compose_intro(writer, item, clip, fps, speed=2, max_s=16.0):
    name, level, desc, floating = item
    title = name.replace("_", " ")
    sub = f"{level} level: {desc}" + ("   (shown with the floating vehicle, needed for it to act)" if floating else "")
    n_max = int(max_s * fps)
    for k, f in enumerate(frames(clip, speed)):
        if k >= n_max:
            break
        img = np.full((H, W, 3), BG, np.uint8)
        text(img, f"Modelled disturbance: {title}", (40, 60), 1.3, th=3)
        text(img, sub, (40, 105), 0.8, (190, 190, 190))
        sw, sh = 1536, 864
        x0, y0 = (W - sw) // 2, 130
        img[y0:y0 + sh, x0:x0 + sw] = cv2.resize(f, (sw, sh), interpolation=cv2.INTER_AREA)
        text(img, f"baseline controller, reference scene, nominal strength, {speed}x speed.   blue arrows: water "
             "velocity (0.1 m/s = 6 cm),  orange arrows: disturbance forces on the bodies", (40, H - 40), 0.7,
             (170, 170, 170), 1)
        writer.write(img)


def compose_test(writer, cond, seed, layout, cur, rb, rr, n, rule, rows, clips, fps, card_lines=None,
                 footer=None):
    key, profile, dset, title, note = cond
    head = [title, note,
            f"test layout {layout}, seed {seed}"
            + (f", current {cur['speed']:.2f} m/s from {cur['direction_deg']:.0f} deg" if "speed" in cur and
               dset != "none" else "")]
    rates = f"over all {n} test episodes of this condition: baseline {rb:.1f} %, residual {rr:.1f} %"
    if card_lines is None:
        card_lines = [(title, 1.6, (235, 235, 235), 3), (note, 1.0, (200, 200, 200), 2),
                      (rates, 0.9, (200, 200, 200), 2),
                      (f"example episode, chosen by a fixed rule ({rule})", 0.8, (160, 160, 160), 2)]
    if card_lines:
        card(writer, card_lines, fps)
    footer = footer or "Example episode chosen by a fixed rule (report, appendix C); the success rates are in chapter 4."
    gens = [frames(c) for c in clips]
    last, ended = [None, None], [False, False]
    sw, sh = 950, 534
    x0 = [(W // 2 - sw) // 2, W // 2 + (W // 2 - sw) // 2]
    y0 = 200

    def draw():
        img = np.full((H, W, 3), BG, np.uint8)
        text(img, head[0], (40, 60), 1.3, th=3)
        text(img, head[1], (40, 105), 0.8, (190, 190, 190))
        text(img, head[2], (40, 145), 0.8, (190, 190, 190))
        for i, lab in enumerate(["Baseline (re-implemented I-AUV controller)", "Baseline + residual policy"]):
            if last[i] is not None:
                img[y0:y0 + sh, x0[i]:x0[i] + sw] = cv2.resize(last[i], (sw, sh), interpolation=cv2.INTER_AREA)
            text(img, lab, (x0[i], y0 - 15), 0.9)
            s, col = outcome(rows[i]) if ended[i] else ("running", (235, 235, 235))
            text(img, f"episode result: {s}", (x0[i], y0 + sh + 50), 0.9, col)
        text(img, rates, (40, H - 70), 0.8, (190, 190, 190))
        text(img, footer, (40, H - 30), 0.7, (150, 150, 150), 1)
        return img

    while True:
        got = False
        for i, g in enumerate(gens):
            f = next(g, None) if not ended[i] else None
            if f is not None:
                last[i], got = f, True
            else:
                ended[i] = True
        if not got:
            break
        writer.write(draw())
    ended[:] = [True, True]
    final = draw()
    for _ in range(int(2 * fps)):                      # both results for 2 s
        writer.write(final)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/Narrow1/best.zip")
    ap.add_argument("--only", default=None, help="test conditions: " + ",".join(c[0] for c in CONDITIONS))
    ap.add_argument("--intro-only", default=None, help="disturbances in the introduction (default: all)")
    ap.add_argument("--no-intro", action="store_true")
    ap.add_argument("--no-tests", action="store_true")
    ap.add_argument("--no-highlights", action="store_true")
    ap.add_argument("--seed", action="append", default=[], metavar="KEY=SEED", help="force the episode of a condition")
    ap.add_argument("--view", default="close", choices=["close", "overview"],
                    help="close: free camera on the tray and the receptacle; overview: the environment's default view")
    ap.add_argument("--distance", type=float, default=1.15, help="camera distance of the close view [m]")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--workers", type=int, default=1, help="record this many episodes in parallel")
    ap.add_argument("--fresh", action="store_true", help="record every clip again")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "videos" / "report")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    forced = {k: int(v) for k, v in (s.split("=") for s in args.seed)}
    base_job = {"model": args.model, "fps": args.fps, "view": args.view, "distance": args.distance,
                "fresh": args.fresh}
    jobs, intro, plan = [], [], []
    # part 1
    if not args.no_intro:
        names = args.intro_only.split(",") if args.intro_only else [d[0] for d in DISTURBANCES]
        for name, level, desc in DISTURBANCES:
            if name not in names:
                continue
            floating = name in NEEDS_FLOATING
            dset = name + (",base_coupling" if floating else "")
            jid = f"intro_{name}"
            jobs.append({**base_job, "id": jid, "scene": "reference", "ctrl": "classical", "seed": 0,
                         "profile": "narrow" if name == "steady_current" else "nominal", "set": dset,
                         "arrows": True, "path": str(args.out / f"{jid}.mp4")})
            intro.append((jid, (name, level, desc, floating)))
    # part 2
    res = None
    if not args.no_tests:
        res = load_results(model_name(args.model))
        load_policy(args.model)                               # export the actor once, before the workers start
        keys = args.only.split(",") if args.only else [c[0] for c in CONDITIONS]
        for cond in CONDITIONS:
            key, profile, dset, title, _ = cond
            if key not in keys:
                continue
            eps = res.get((profile, dset))
            if not eps:
                print(f"[{key}] no evaluation results for profile {profile}, disturbances {dset} - skipped")
                continue
            seed, rb, rr, n, rule = pick(eps)
            if key in forced:
                seed, rule = forced[key], "chosen by hand"
            print(f"[{key}] {title}: seed {seed} ({rule}); baseline {rb:.1f} %, residual {rr:.1f} % over {n} episodes",
                  flush=True)
            full = {"current": 176, "calm": 88}.get(key)
            if full and n < full:
                print(f"    WARNING: only {n} test episodes of this condition in episodes.csv, the report uses {full}: "
                      "the rates shown in the video will not match the report (re-run the evaluation of the model first)")
            plan.append((cond, seed, rb, rr, n, rule, eps))
            for ctrl in ("classical", "residual"):
                jid = f"{key}_{seed}_{ctrl}"
                jobs.append({**base_job, "id": jid, "profile": profile, "set": dset, "seed": seed, "ctrl": ctrl,
                             "path": str(args.out / f"{jid}.mp4")})
    # highlights (trained current)
    highlights, hl_rates = [], (0, 0, 0)
    if not args.no_highlights:
        res = res if res is not None else load_results(model_name(args.model))
        load_policy(args.model)
        cond = next(c for c in CONDITIONS if c[0] == "current")
        eps = res.get((cond[1], cond[2]), {})
        lost, mis = pick_highlights(eps)
        hl_rates = pick(eps)[1:4] if eps else (0, 0, 0)
        for kind, sel, zoom in [("lost", lost, False), ("misaligned", mis, False), ("misaligned_zoom", mis, True)]:
            if sel is None:
                continue
            seed, rule = sel
            if kind != "misaligned_zoom":
                highlights.append((kind, seed, rule))
            for ctrl in ("classical", "residual"):
                jid = f"hl_{kind}_{seed}_{ctrl}"
                jobs.append({**base_job, "id": jid, "profile": cond[1], "set": cond[2], "seed": seed, "ctrl": ctrl,
                             "zoom": zoom, "path": str(args.out / f"{jid}.mp4")})
        for kind, seed, rule in highlights:
            print(f"[highlight {kind}] seed {seed}: {rule}")
    # record
    done = {}
    if args.workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as ex:
            futs = [ex.submit(record, j) for j in jobs]
            print(f"recording {len(jobs)} episodes with {args.workers} workers (finished clips are reused) ...", flush=True)
            for k, fut in enumerate(as_completed(futs), 1):
                jid, row, cur = fut.result()
                done[jid] = (row, cur)
                print(f"    [{k}/{len(jobs)}] recorded {jid}", flush=True)
    else:
        for j in jobs:
            jid, row, cur = record(j)
            done[jid] = (row, cur)
            print(f"    recorded {jid}", flush=True)
    # compose
    joined = args.out / "report_video_mp4v.mp4"
    writer = cv2.VideoWriter(str(joined), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
    card(writer, [("Residual reinforcement learning for subsea connector insertion", 1.4, (235, 235, 235), 3),
                  ("simulation video of the report", 1.0, (200, 200, 200), 2)], args.fps, 3.0)
    if intro:
        card(writer, [("Part 1: the modelled disturbances", 1.4, (235, 235, 235), 3),
                      ("each disturbance alone, with the baseline controller doing the task", 0.9, (200, 200, 200), 2),
                      ("the residual policy was trained on the steady current only", 0.9, (200, 200, 200), 2)],
             args.fps, 3.0)
        for jid, item in intro:
            compose_intro(writer, item, args.out / f"{jid}.mp4", args.fps)
    def write_highlights(w):
        cond = next(c for c in CONDITIONS if c[0] == "current")
        for kind, seed, rule in highlights:
            rows = [done[f"hl_{kind}_{seed}_{c}"][0] for c in ("classical", "residual")]
            cur = done[f"hl_{kind}_{seed}_classical"][1]
            title = ("The baseline loses the connector, the residual policy inserts it" if kind == "lost" else
                     "The baseline inserts with a large sideways error, the residual policy aligns and seats it")
            lines = [(title, 1.1, (235, 235, 235), 3), ("current 0.30-0.50 m/s, test layout never used in training",
                                                        0.9, (200, 200, 200), 2),
                     (f"selected example to show the difference clearly: {rule}", 0.8, (160, 160, 160), 2)]
            foot = "Selected example (report, appendix C); the success rates over all test episodes are in chapter 4."
            compose_test(w, (cond[0], cond[1], cond[2], title, "selected example, current 0.30-0.50 m/s"), seed,
                         rows[0]["layout"], cur, *hl_rates, rule, rows,
                         [args.out / f"hl_{kind}_{seed}_{c}.mp4" for c in ("classical", "residual")], args.fps,
                         card_lines=lines, footer=foot)
            if kind == "misaligned" and f"hl_misaligned_zoom_{seed}_classical" in done:
                compose_test(w, (cond[0], cond[1], cond[2], "Close-up of the insertion (half speed)",
                                 "the same episode, from the Align phase on"), seed, rows[0]["layout"], cur, *hl_rates,
                             rule, rows, [args.out / f"hl_misaligned_zoom_{seed}_{c}.mp4" for c in
                                          ("classical", "residual")], args.fps, card_lines=[], footer=foot)

    if highlights:
        eps = load_results(model_name(args.model)).get(("narrow", "steady_current"), {})
        for kind, seed, rule in highlights:
            for c in ("classical", "residual"):
                row, ref = done[f"hl_{kind}_{seed}_{c}"][0], eps.get(seed, {}).get(c)
                same = ref is not None and int(ref["success"]) == row["success"] and \
                    ref["failure_reason"] == row["failure_reason"]
                print(f"[highlight {kind}] {c:9s} {'success' if row['success'] else 'failed: ' + row['failure_reason']}"
                      f"{'' if same else '  WARNING: differs from episodes.csv'}")
        card(writer, [("Two clear examples", 1.4, (235, 235, 235), 3),
                      ("selected episodes in the trained current (the full comparison follows)", 0.9,
                       (200, 200, 200), 2)], args.fps, 3.0)
        write_highlights(writer)
        hw = cv2.VideoWriter(str(args.out / "highlights_mp4v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
        write_highlights(hw)
        hw.release()
    log = []
    if plan:
        card(writer, [("Part 2: baseline against the residual policy", 1.4, (235, 235, 235), 3),
                      ("the same test episode on a test layout never used in training", 0.9, (200, 200, 200), 2)],
             args.fps, 3.0)
    for cond, seed, rb, rr, n, rule, eps in plan:
        key = cond[0]
        rows, clips, cur = [], [], {}
        for ctrl in ("classical", "residual"):
            jid = f"{key}_{seed}_{ctrl}"
            row, cur = done[jid]
            ref = eps.get(seed, {}).get(ctrl)
            same = ref is not None and int(ref["success"]) == row["success"] and ref["failure_reason"] == row["failure_reason"]
            print(f"[{key}] {ctrl:9s} {'success' if row['success'] else 'failed: ' + row['failure_reason']}  "
                  f"(t = {row['t']:.1f} s){'' if same or ref is None else '  WARNING: differs from episodes.csv'}")
            rows.append(row)
            clips.append(args.out / f"{jid}.mp4")
        compose_test(writer, cond, seed, rows[0]["layout"], cur, rb, rr, n, rule, rows, clips, args.fps)
        log.append({"condition": key, "seed": seed, "layout": rows[0]["layout"], "rule": rule,
                    "baseline": rows[0]["success"], "residual": rows[1]["success"],
                    "baseline_rate": round(rb, 1), "residual_rate": round(rr, 1), "episodes": n})
    writer.release()
    (args.out / "episodes_in_video.json").write_text(json.dumps(log, indent=1))
    for src, dst in [(joined, args.out / "report_video.mp4"), (args.out / "highlights_mp4v.mp4",
                                                                 args.out / "highlights.mp4")]:
        if not src.exists():
            continue
        if shutil.which("ffmpeg"):
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-preset",
                            "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", str(dst)], check=True)
            print(f"video: {dst}")
        else:
            print(f"video: {src} (install ffmpeg for an H.264 version)")


if __name__ == "__main__":
    main()
