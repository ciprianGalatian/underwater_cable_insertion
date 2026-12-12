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

"""Interactive scene editor: MuJoCo viewer + control panel. Edit everything, see it live, save to YAML.

    python editor.py                       # edits config/scene.yaml
    python editor.py --config config/my_scene.yaml

In the MuJoCo viewer
  * double-click an object to select it (the panel jumps to it)
  * Ctrl + right-drag  : move the selected object      Ctrl + left-drag : rotate it
  * movable objects: tray, receptacle, junction box, props, cable anchors and the translucent cable
    handles (waypoints / loose ends). The robot/UUV base is positioned with the panel fields
    (it is a free-floating vehicle held by station keeping; dragging it in the viewer only pushes it).
In the panel
  * type exact values (Enter applies), arrows nudge, stiffness presets for cables
  * Add / duplicate / delete cables and props, choose the target cable (the one with the connector)
  * 'Simulate' runs the physics live (cables sag and settle with the stiffness you chose)
  * 'Validate' runs the feasibility + physics checks, 'Test episode' runs the classical baseline once
  * 'Save' writes the YAML and builds model/ (used by run.py, train.py, evaluate.py)
Shape changes (cable paths, tray, sizes ...) rebuild the model automatically when you stop dragging.
"""
from __future__ import annotations

import argparse
import copy
import math
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import colorchooser, filedialog, messagebox, ttk

import mujoco
import mujoco.viewer
import numpy as np

from sim.config import MODEL_DIR, ROOT, SCENE_YAML, STIFFNESS_PRESETS, load_scene, normalize_scene, save_scene
from sim.geometry import mat_to_quat, mat_to_rpy_deg, quat_to_mat, rpy_deg_to_mat
from sim.kinematics import ArmKinematics
from sim.physics import MENAGERIE_HOME, LabPhysics
from sim.scene import build_scene

WORK_DIR = ROOT / "model_editor"
READY_TCP = np.array([0.50, 0.0, 0.15])
READY_R = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])


def fmt(v: float) -> str:
    return f"{v:.6g}"


class Editor:
    def __init__(self, cfg_path: Path):
        self.cfg_path = Path(cfg_path)
        self.cfg, load_error = self._load(self.cfg_path)
        self.saved_cfg = copy.deepcopy(self.cfg)
        self.viewer = None
        self.physics: LabPhysics | None = None
        self.items: dict[str, tuple] = {}
        self.dirty_structure = False
        self.last_change = 0.0
        self.handles: dict[int, dict] = {}          # mocap id -> handle description
        self.last_mocap: dict[int, tuple] = {}
        self.busy = False

        self.root = tk.Tk()
        self.root.title("Sawyer cable lab - scene editor")
        self.root.geometry("560x880")
        self.simulate = tk.BooleanVar(value=True)
        self.auto_rebuild = tk.BooleanVar(value=True)
        self._build_ui()
        self.rebuild()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(30, self.tick)
        if load_error:
            self.root.after(200, lambda: messagebox.showwarning(
                "Scene has invalid values", f"{load_error}\n\nFix the value(s) in the panel; the model is built "
                                            f"once they are valid."))

    @staticmethod
    def _load(path: Path):
        """Load the scene; a file with invalid values still opens (so it can be fixed here)."""
        try:
            return load_scene(path), None
        except ValueError as exc:
            return load_scene(path, check=False), str(exc)

    # ================================================================== UI
    def _build_ui(self):
        top = ttk.Frame(self.root, padding=4)
        top.pack(fill="x")
        for text, cmd in (("Save", self.save), ("Save as...", self.save_as), ("Reload file", self.reload),
                          ("Rebuild now", self.rebuild), ("Validate", self.validate), ("Test episode", self.test_episode)):
            ttk.Button(top, text=text, command=cmd).pack(side="left", padx=1)
        opts = ttk.Frame(self.root, padding=(4, 0))
        opts.pack(fill="x")
        ttk.Checkbutton(opts, text="Simulate", variable=self.simulate).pack(side="left")
        ttk.Checkbutton(opts, text="Auto rebuild", variable=self.auto_rebuild).pack(side="left", padx=6)
        ttk.Button(opts, text="Reset physics", command=self.reset_physics).pack(side="left", padx=2)
        ttk.Button(opts, text="Camera views", command=self.camera_views).pack(side="left", padx=2)
        ttk.Button(opts, text="Reopen viewer", command=self.open_viewer).pack(side="left", padx=2)

        add = ttk.Frame(self.root, padding=4)
        add.pack(fill="x")
        ttk.Button(add, text="+ straight cable", command=lambda: self.add_cable("straight")).pack(side="left")
        ttk.Button(add, text="+ bent cable", command=lambda: self.add_cable("bent")).pack(side="left", padx=2)
        ttk.Button(add, text="+ prop", command=self.add_prop).pack(side="left", padx=2)
        ttk.Button(add, text="Duplicate", command=self.duplicate).pack(side="left", padx=2)
        ttk.Button(add, text="Delete", command=self.delete).pack(side="left", padx=2)

        pane = ttk.PanedWindow(self.root, orient="vertical")
        pane.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(pane, show="tree", height=12)
        self.tree.bind("<<TreeviewSelect>>", lambda e: self.show_properties())
        pane.add(self.tree, weight=1)
        holder = ttk.Frame(pane)
        pane.add(holder, weight=3)
        canvas = tk.Canvas(holder, highlightthickness=0)
        sb = ttk.Scrollbar(holder, orient="vertical", command=canvas.yview)
        self.form = ttk.Frame(canvas, padding=6)
        self.form.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.form, anchor="nw")
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.status = tk.StringVar(value="")
        ttk.Label(self.root, textvariable=self.status, relief="sunken", anchor="w", padding=3).pack(fill="x")

    def refresh_tree(self, select: str | None = None):
        sel = select or (self.tree.selection()[0] if self.tree.selection() else None)
        self.tree.delete(*self.tree.get_children())
        self.items = {}

        def add(parent, iid, text, ref):
            self.tree.insert(parent, "end", iid=iid, text=text, open=True)
            self.items[iid] = ref
        add("", "robot", "Robot / UUV base", ("robot",))
        add("", "gripper", "Gripper", ("gripper",))
        add("", "connector", "Connector (plug)", ("connector",))
        add("", "tray", "Tray (parked connector)", ("tray",))
        add("", "receptacle", "Receptacle (socket)", ("receptacle",))
        add("", "junction_box", "Junction box", ("junction_box",))
        add("", "water", "Water / current / simulation", ("water",))
        add("", "cameras", "Cameras (plug-in)", ("none",))
        for cam in ("hull_camera", "wrist_camera"):
            add("cameras", f"cam:{cam}", cam, ("camera", cam))
        add("", "cables", "Cables", ("none",))
        target = self.cfg["task"]["target_cable"]
        for i, c in enumerate(self.cfg["cables"]):
            star = "  * target (connector)" if c["name"] == target else ""
            add("cables", f"cable:{i}", f"{c['name']}  E={c['youngs_modulus']:.3g} Pa{star}", ("cable", i))
        add("", "props", "Props / obstacles", ("none",))
        for i, p in enumerate(self.cfg["props"]):
            add("props", f"prop:{i}", f"{p['name']} ({p['type']})", ("prop", i))
        if sel and self.tree.exists(sel):
            self.tree.selection_set(sel)
            self.tree.see(sel)

    def selected(self):
        s = self.tree.selection()
        return self.items.get(s[0]) if s else None

    # ---------------------------------------------------------------- form helpers
    def _clear_form(self):
        for w in self.form.winfo_children():
            w.destroy()
        self._row = 0

    def _label(self, text, bold=False):
        ttk.Label(self.form, text=text, font=("TkDefaultFont", 9, "bold") if bold else None).grid(
            row=self._row, column=0, columnspan=4, sticky="w", pady=(8 if bold else 2, 2))
        self._row += 1

    def _vec(self, label, getter, setter, n=3, step=0.005, structural=True):
        ttk.Label(self.form, text=label).grid(row=self._row, column=0, sticky="w")
        vals = list(getter())
        vars_ = []
        for k in range(n):
            v = tk.StringVar(value=fmt(vals[k]))
            sp = ttk.Spinbox(self.form, from_=-1e9, to=1e9, increment=step, textvariable=v, width=10)
            sp.grid(row=self._row, column=1 + k, padx=1, sticky="w")
            vars_.append(v)

            def commit(*_):
                try:
                    new = [float(x.get()) for x in vars_]
                except ValueError:
                    return
                old = list(getter())
                if new == [float(o) for o in old]:
                    return
                setter(new)
                if not self._validate_cfg():          # e.g. negative damping: refuse and restore
                    setter(old)
                    for var, o in zip(vars_, old):
                        var.set(fmt(o))
                    return
                self.changed(structural)
            sp.configure(command=commit)
            sp.bind("<Return>", commit)
            sp.bind("<FocusOut>", commit)
        self._row += 1
        return vars_

    def _num(self, label, getter, setter, step=0.001, structural=True):
        return self._vec(label, lambda: [getter()], lambda v: setter(v[0]), n=1, step=step, structural=structural)

    def _choice(self, label, values, getter, setter, structural=True):
        ttk.Label(self.form, text=label).grid(row=self._row, column=0, sticky="w")
        v = tk.StringVar(value=str(getter()))
        cb = ttk.Combobox(self.form, values=values, textvariable=v, state="readonly", width=16)
        cb.grid(row=self._row, column=1, columnspan=2, sticky="w")
        cb.bind("<<ComboboxSelected>>", lambda e: (setter(v.get()), self.changed(structural)))
        self._row += 1

    def _text(self, label, getter, setter, structural=True):
        ttk.Label(self.form, text=label).grid(row=self._row, column=0, sticky="w")
        v = tk.StringVar(value=str(getter()))
        e = ttk.Entry(self.form, textvariable=v, width=24)
        e.grid(row=self._row, column=1, columnspan=3, sticky="w")
        e.bind("<Return>", lambda ev: (setter(v.get()), self.changed(structural)))
        self._row += 1

    def _button(self, text, cmd):
        ttk.Button(self.form, text=text, command=cmd).grid(row=self._row, column=0, columnspan=2, sticky="w", pady=2)
        self._row += 1

    def _color(self, label, obj):
        def pick():
            rgb = colorchooser.askcolor(tuple(int(255 * c) for c in obj["color"][:3]), title=label)[0]
            if rgb:
                obj["color"] = [rgb[0] / 255, rgb[1] / 255, rgb[2] / 255, obj["color"][3]]
                self.changed(True)
        self._button(f"{label}...", pick)

    @staticmethod
    def _rpy_setter(d, key):
        def f(v):
            d[key] = list(v)
        return f

    # ---------------------------------------------------------------- property pages
    def show_properties(self):
        self._clear_form()
        ref = self.selected()
        if not ref or ref[0] == "none":
            self._label("Select an item in the list (or double-click an object in the viewer).")
            return
        kind = ref[0]
        c = self.cfg
        if kind == "robot":
            r = c["robot"]
            self._label("Robot base on the UUV (nominal station-keeping pose)", True)
            self._vec("position [m]", lambda: r["base_pos"], self._rpy_setter(r, "base_pos"), structural=False)
            self._vec("roll pitch yaw [deg]", lambda: r["base_rpy"], self._rpy_setter(r, "base_rpy"), step=1.0, structural=False)
            self._num("arm buoyancy / weight", lambda: r["arm_buoyancy_ratio"], lambda v: r.__setitem__("arm_buoyancy_ratio", v), 0.05)
            h = r["uuv_hull"]
            self._label("UUV hull", True)
            self._vec("half size [m]", lambda: h["size"], self._rpy_setter(h, "size"))
            self._vec("offset in base frame [m]", lambda: h["offset"], self._rpy_setter(h, "offset"))
        elif kind == "gripper":
            g = c["robot"]["gripper"]
            self._label("Parallel gripper (force-limited, coupled fingers)", True)
            self._num("max opening [m]", lambda: g["max_opening"], lambda v: g.__setitem__("max_opening", v))
            self._num("grip force per finger [N]", lambda: g["grip_force"], lambda v: g.__setitem__("grip_force", v), 5.0)
            self._num("pad friction", lambda: g["pad_friction"], lambda v: g.__setitem__("pad_friction", v), 0.1)
            self._num("mass [kg]", lambda: g["mass"], lambda v: g.__setitem__("mass", v), 0.05)
        elif kind == "connector":
            k = c["connector"]
            self._label("Connector (plug) carried by the target cable", True)
            self._vec("housing L W H [m]", lambda: k["housing_size"], self._rpy_setter(k, "housing_size"), step=0.002)
            self._vec("nose L W H [m]", lambda: k["nose_size"], self._rpy_setter(k, "nose_size"), step=0.002)
            self._num("boot length [m]", lambda: k["boot_length"], lambda v: k.__setitem__("boot_length", v))
            self._num("boot radius [m]", lambda: k["boot_radius"], lambda v: k.__setitem__("boot_radius", v))
            self._num("mass [kg]", lambda: k["mass"], lambda v: k.__setitem__("mass", v), 0.02)
        elif kind == "tray":
            t = c["tray"]
            self._label("Tray: pos = grasp centre of the parked connector, yaw = nose direction", True)
            self._vec("position [m]", lambda: t["pos"], self._rpy_setter(t, "pos"))
            self._vec("roll pitch yaw [deg]", lambda: t["rpy"], self._rpy_setter(t, "rpy"), step=5.0)
            self._num("guide clearance [m]", lambda: t["clearance"], lambda v: t.__setitem__("clearance", v), 0.0005)
        elif kind == "receptacle":
            r = c["receptacle"]
            self._label("Receptacle: pos = funnel mouth centre, yaw = insertion direction", True)
            self._vec("position [m]", lambda: r["pos"], self._rpy_setter(r, "pos"))
            self._vec("roll pitch yaw [deg]", lambda: r["rpy"], self._rpy_setter(r, "rpy"), step=5.0)
            for key, step in (("clearance", 0.0002), ("depth", 0.005), ("funnel_depth", 0.002),
                              ("funnel_extra", 0.002), ("face_half", 0.002), ("friction", 0.05)):
                self._num(key, lambda key=key: r[key], lambda v, key=key: r.__setitem__(key, v), step)
        elif kind == "junction_box":
            j = c["junction_box"]
            self._label("Junction box (cable termination at the far end)", True)
            self._vec("position [m]", lambda: j["pos"], self._rpy_setter(j, "pos"), structural=False)
            self._vec("half size [m]", lambda: j["size"], self._rpy_setter(j, "size"))
        elif kind == "water":
            w = c["water"]
            self._label("Water (live)", True)
            self._choice("enabled", ["True", "False"], lambda: w["enabled"],
                         lambda v: w.__setitem__("enabled", v == "True"), structural=False)
            self._num("density [kg/m3]", lambda: w["density"], lambda v: w.__setitem__("density", v), 5.0, structural=False)
            self._num("viscosity [Pa s]", lambda: w["viscosity"], lambda v: w.__setitem__("viscosity", v), 0.0001, structural=False)
            self._vec("current [m/s]", lambda: w["current"], self._rpy_setter(w, "current"), step=0.02, structural=False)
            s = c["simulation"]
            self._label("Simulation (rebuild)", True)
            self._num("timestep [s]", lambda: s["timestep"], lambda v: s.__setitem__("timestep", v), 0.0005)
            self._num("control rate [Hz]", lambda: s["control_hz"], lambda v: s.__setitem__("control_hz", v), 5)
            self._num("settle time [s]", lambda: s["settle_time"], lambda v: s.__setitem__("settle_time", v), 0.5)
        elif kind == "camera":
            cam = c["cameras"][ref[1]]
            frame = "robot base" if ref[1] == "hull_camera" else "gripper (z = approach)"
            self._label(f"{ref[1]} (plug-in perception); coordinates in the {frame} frame", True)
            self._vec("position [m]", lambda: cam["pos"], self._rpy_setter(cam, "pos"))
            self._vec("look at [m]", lambda: cam["look_at"], self._rpy_setter(cam, "look_at"))
            self._num("vertical FOV [deg]", lambda: cam["fovy"], lambda v: cam.__setitem__("fovy", v), 2.0)
            self._vec("resolution [px]", lambda: cam["resolution"], lambda v: cam.__setitem__("resolution", [int(x) for x in v]), n=2, step=16)
        elif kind == "cable":
            self._cable_page(ref[1])
        elif kind == "prop":
            p = c["props"][ref[1]]
            self._label("Static obstacle", True)
            self._text("name", lambda: p["name"], lambda v: p.__setitem__("name", v.strip() or p["name"]))
            self._choice("type", ["box", "sphere", "capsule", "cylinder", "ellipsoid"], lambda: p["type"],
                         lambda v: p.__setitem__("type", v))
            self._vec("position [m]", lambda: p["pos"], self._rpy_setter(p, "pos"), structural=False)
            self._vec("roll pitch yaw [deg]", lambda: p["rpy"], self._rpy_setter(p, "rpy"), step=5.0, structural=False)
            self._vec("size [m] (half / radius)", lambda: p["size"], self._rpy_setter(p, "size"), step=0.005)
            self._num("friction", lambda: p["friction"], lambda v: p.__setitem__("friction", v), 0.05)
            self._color("Colour", p)

    def _cable_page(self, i):
        cab = self.cfg["cables"][i]
        target = self.cfg["task"]["target_cable"] == cab["name"]
        self._label(f"Cable '{cab['name']}'" + ("  (target: carries the connector)" if target else ""), True)
        self._text("name", lambda: cab["name"], lambda v: self.rename_cable(i, v))
        r = cab["radius"]
        ei = cab["youngs_modulus"] * math.pi * r ** 4 / 4
        self._label(f"bending stiffness EI = {ei:.4g} N m^2   (E*pi*r^4/4)")
        presets = [f"{k}  ({v:.0e} Pa)" for k, v in STIFFNESS_PRESETS.items()]

        def preset(v):
            e = STIFFNESS_PRESETS[v.split()[0]]
            cab["youngs_modulus"] = e
            cab["shear_modulus"] = e / 2.9   # Poisson ratio ~0.45 (polymer jacket)
        self._choice("stiffness preset", presets, lambda: "", preset)
        self._num("Young's modulus E [Pa]", lambda: cab["youngs_modulus"], lambda v: cab.__setitem__("youngs_modulus", v), 1e6)
        self._num("shear modulus G [Pa]", lambda: cab["shear_modulus"], lambda v: cab.__setitem__("shear_modulus", v), 1e6)
        for key, step in (("radius", 0.0005), ("density", 50.0), ("segment_length", 0.005), ("damping", 0.001),
                          ("friction", 0.05)):
            self._num(key, lambda key=key: cab[key], lambda v, key=key: cab.__setitem__(key, v), step)
        self._color("Colour", cab)
        a = cab["anchor"]
        self._label("Anchor (start of the cable)", True)
        self._choice("type", ["fixed", "free"], lambda: a["type"], lambda v: a.__setitem__("type", v))
        self._vec("position [m]", lambda: a["pos"], self._rpy_setter(a, "pos"))
        self._vec("direction (fixed)", lambda: a.get("direction", [-1, 0, 0]), self._rpy_setter(a, "direction"), step=0.1)
        self._label("Shape: waypoints between anchor and end (spline). No waypoints = straight.", True)
        for k in range(len(cab["path"])):
            self._vec(f"waypoint {k}", lambda k=k: cab["path"][k], lambda v, k=k: cab["path"].__setitem__(k, list(v)))
        self._button("Add waypoint (midpoint of the last span)", lambda: self.add_waypoint(i))
        if cab["path"]:
            self._button("Remove last waypoint", lambda: (cab["path"].pop(), self.changed(True), self.show_properties()))
            self._button("Make straight (remove all waypoints)", lambda: (cab["path"].clear(), self.changed(True), self.show_properties()))
        if target:
            self._label("End: connector parked in the tray (move the tray to move it)")
        else:
            self._vec("end position [m]", lambda: cab["end"], self._rpy_setter(cab, "end"))
            self._button("Make this the TARGET cable (gets the connector)", lambda: self.make_target(i))

    # ================================================================== editing actions
    def changed(self, structural: bool):
        self._validate_cfg()
        self.last_change = time.time()
        if structural:
            self.dirty_structure = True
            self.status.set("Shape changed - rebuilding when idle ..." if self.auto_rebuild.get() else
                            "Shape changed - press 'Rebuild now'")
        else:
            self.apply_live()
        self._update_title()

    def _validate_cfg(self) -> bool:
        """Check the edited config (the form keeps references into self.cfg, so it is never replaced)."""
        try:
            normalize_scene(copy.deepcopy(self.cfg))
            return True
        except ValueError as exc:
            messagebox.showerror("Invalid scene", str(exc))
            return False

    def _update_title(self):
        dirty = self.cfg != self.saved_cfg
        self.root.title(("* " if dirty else "") + f"scene editor - {self.cfg_path.name}")

    def rename_cable(self, i, new):
        new = new.strip()
        if not new or any(c["name"] == new for c in self.cfg["cables"]):
            return
        if self.cfg["task"]["target_cable"] == self.cfg["cables"][i]["name"]:
            self.cfg["task"]["target_cable"] = new
        self.cfg["cables"][i]["name"] = new

    def _unique(self, base, existing):
        k, name = 1, base
        while name in existing:
            k += 1
            name = f"{base}_{k}"
        return name

    def add_cable(self, shape):
        names = [c["name"] for c in self.cfg["cables"]] + [p["name"] for p in self.cfg["props"]]
        jb = self.cfg["junction_box"]
        used_y = [c["anchor"]["pos"][1] for c in self.cfg["cables"]]
        y = next((yy for yy in np.arange(jb["pos"][1] - jb["size"][1] + 0.06, jb["pos"][1] + jb["size"][1] - 0.05, 0.08)
                  if all(abs(yy - u) > 0.06 for u in used_y)), 0.0)
        x0 = jb["pos"][0] - jb["size"][0]
        r = 0.006
        z = r + 0.001
        c = {"name": self._unique(f"{shape}_cable", names),
             "anchor": {"type": "fixed", "pos": [x0, float(y), z], "direction": [-1.0, 0.0, 0.0]},
             "path": [] if shape == "straight" else [[x0 - 0.15, float(y) - 0.05, z], [x0 - 0.30, float(y) + 0.05, z]],
             "end": [x0 - 0.45, float(y), z], "radius": r, "density": 1600.0,
             "youngs_modulus": 2e8 if shape == "straight" else 5e6,
             "shear_modulus": (2e8 if shape == "straight" else 5e6) / 2.9,
             "damping": 0.002, "segment_length": 0.05, "friction": 0.7,
             "color": [0.15, 0.15, 0.17, 1.0] if shape == "straight" else [0.2, 0.45, 0.85, 1.0]}
        self.cfg["cables"].append(c)
        self.changed(True)
        self.refresh_tree(f"cable:{len(self.cfg['cables']) - 1}")

    def add_waypoint(self, i):
        cab = self.cfg["cables"][i]
        pts = [cab["anchor"]["pos"]] + cab["path"]
        end = cab["end"] if cab["end"] != "connector" else self.cfg["tray"]["pos"]
        mid = ((np.array(pts[-1]) + np.array(end)) / 2).tolist()
        cab["path"].append(mid)
        self.changed(True)
        self.show_properties()

    def make_target(self, i):
        """Give the connector to cable i. The previous target gets back its own loose end (remembered),
        or a point on the sea floor beyond its last shape point - never the tray (that is the connector)."""
        old = self.cfg["task"]["target_cable"]
        new = self.cfg["cables"][i]
        if new["name"] == old:
            return
        self._prev_end = getattr(self, "_prev_end", {})
        self._prev_end[new["name"]] = list(new["end"])
        for c in self.cfg["cables"]:
            if c["name"] == old:
                end = self._prev_end.get(old)
                if end is None:
                    last = np.array((c["path"] or [c["anchor"]["pos"]])[-1], float)
                    away = last[:2] - np.array(c["anchor"]["pos"][:2], float)
                    if np.linalg.norm(away) < 1e-6:
                        away = np.array(c["anchor"].get("direction", [-1, 0, 0])[:2], float)
                    away /= max(np.linalg.norm(away), 1e-9)
                    end = [float(last[0] + 0.25 * away[0]), float(last[1] + 0.25 * away[1]), c["radius"] + 0.001]
                c["end"] = end
        new["end"] = "connector"
        self.cfg["task"]["target_cable"] = new["name"]
        self.changed(True)
        self.refresh_tree(f"cable:{i}")

    def add_prop(self):
        names = [c["name"] for c in self.cfg["cables"]] + [p["name"] for p in self.cfg["props"]]
        self.cfg["props"].append({"name": self._unique("prop", names), "type": "box", "pos": [1.0, -0.6, 0.05],
                                  "rpy": [0.0, 0.0, 0.0], "size": [0.05, 0.05, 0.05],
                                  "color": [0.4, 0.4, 0.4, 1.0], "friction": 0.8})
        self.changed(True)
        self.refresh_tree(f"prop:{len(self.cfg['props']) - 1}")

    def duplicate(self):
        ref = self.selected()
        if not ref or ref[0] not in ("cable", "prop"):
            return
        names = [c["name"] for c in self.cfg["cables"]] + [p["name"] for p in self.cfg["props"]]
        if ref[0] == "cable":
            c = copy.deepcopy(self.cfg["cables"][ref[1]])
            c["name"] = self._unique(c["name"], names)
            shift = np.array([0.0, 0.08, 0.0])
            c["anchor"]["pos"] = (np.array(c["anchor"]["pos"]) + shift).tolist()
            c["path"] = [(np.array(p) + shift).tolist() for p in c["path"]]
            if c["end"] == "connector":
                c["end"] = (np.array(self.cfg["tray"]["pos"]) + shift + [0.3, 0, -0.3]).tolist()
            else:
                c["end"] = (np.array(c["end"]) + shift).tolist()
            self.cfg["cables"].append(c)
        else:
            p = copy.deepcopy(self.cfg["props"][ref[1]])
            p["name"] = self._unique(p["name"], names)
            p["pos"][1] += 0.15
            self.cfg["props"].append(p)
        self.changed(True)
        self.refresh_tree()

    def delete(self):
        ref = self.selected()
        if not ref:
            return
        if ref[0] == "cable":
            name = self.cfg["cables"][ref[1]]["name"]
            if name == self.cfg["task"]["target_cable"]:
                messagebox.showwarning("Target cable", "Make another cable the target before deleting this one.")
                return
            del self.cfg["cables"][ref[1]]
        elif ref[0] == "prop":
            del self.cfg["props"][ref[1]]
        else:
            return
        self.changed(True)
        self.refresh_tree("cables" if ref[0] == "cable" else "props")

    # ================================================================== model / viewer
    def rebuild(self):
        cam_state = None
        if self.viewer is not None:
            try:
                cam = self.viewer.cam
                cam_state = (cam.lookat.copy(), cam.distance, cam.azimuth, cam.elevation)
                self.viewer.close()
            except Exception:
                pass
            self.viewer = None
        try:
            build_scene(self.cfg, out_dir=WORK_DIR, editor_markers=True)
            self.physics = LabPhysics(WORK_DIR)
        except Exception as exc:  # keep the editor alive, show the error
            messagebox.showerror("Build failed", f"{type(exc).__name__}: {exc}")
            self.status.set("Build failed - fix the value and rebuild")
            self.dirty_structure = False
            return
        p = self.physics
        self.kin = ArmKinematics(p)
        self.ready_q, ok, _, _ = self.kin.ik(READY_TCP, READY_R, MENAGERIE_HOME, posture=MENAGERIE_HOME, iters=400)
        self._collect_handles()     # before reset_physics: its snapshot must cover the new model's handles
        self.reset_physics()
        self.dirty_structure = False
        self.open_viewer(cam_state)
        self.refresh_tree()
        self.show_properties()
        n = sum(c["n_segments"] for c in p.meta["cables"])
        self.status.set(f"Built: {len(p.meta['cables'])} cables ({n} segments), {p.model.nv} DoF. "
                        f"Ctrl+right-drag moves, Ctrl+left-drag rotates.")
        self._update_title()

    def reset_physics(self):
        if self.physics is None:
            return
        p = self.physics
        m, d = p.model, p.data
        mujoco.mj_resetData(m, d)
        p.set_arm_qpos(self.ready_q)
        d.qpos[p.finger_qadr] = p.meta["robot"]["finger_open_q"]
        p.set_gripper(False)
        self.apply_live()
        mujoco.mj_forward(m, d)
        self._snapshot()

    def open_viewer(self, cam_state=None):
        if self.physics is None:
            return
        if self.viewer is not None and self.viewer.is_running():
            return
        self.viewer = mujoco.viewer.launch_passive(self.physics.model, self.physics.data)
        with self.viewer.lock():
            if cam_state:
                self.viewer.cam.lookat[:], self.viewer.cam.distance, self.viewer.cam.azimuth, self.viewer.cam.elevation = cam_state
            else:
                self.viewer.cam.lookat[:] = [0.75, 0.0, 0.25]
                self.viewer.cam.distance, self.viewer.cam.azimuth, self.viewer.cam.elevation = 2.2, 205, -28

    def _collect_handles(self):
        """Map mocap bodies to config entries so viewer drags write back into the YAML."""
        m = self.physics.model
        self.handles = {}

        def add(body, **kw):
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
            if bid >= 0 and m.body_mocapid[bid] >= 0:
                self.handles[int(m.body_mocapid[bid])] = {"body": body, "bid": bid, **kw}
        add("uuv_target", kind="robot", structural=False)   # station-keeping set-point of the UUV
        add("tray", kind="tray", structural=True)
        add("receptacle", kind="receptacle", structural=True)
        add("junction_box", kind="junction_box", structural=False)
        for i, p in enumerate(self.cfg["props"]):
            add(p["name"], kind="prop", index=i, structural=False)
        for c in self.physics.meta["cables"]:
            if c["anchor_fixed"]:
                i = [x["name"] for x in self.cfg["cables"]].index(c["name"])
                h0 = float(np.linalg.norm(np.subtract(c["nodes"][1], c["nodes"][0])))
                add(f"{c['name']}_anchor", kind="anchor", index=i, offset=h0 / 2, structural=True)
        for mk in self.physics.meta.get("editor_markers", []):
            i = [x["name"] for x in self.cfg["cables"]].index(mk["cable"])
            add(mk["body"], kind="marker", index=i, marker=mk, structural=True)

    def _snapshot(self):
        d = self.physics.data
        self.last_mocap = {k: (d.mocap_pos[k].copy(), d.mocap_quat[k].copy()) for k in self.handles}

    def apply_live(self):
        """Push live-editable values (poses of rigid objects, water) into the running model."""
        if self.physics is None:
            return
        p, c = self.physics, self.cfg
        d = p.data
        w = c["water"]
        p.set_water(w["density"] if w["enabled"] else 0.0, w["viscosity"] if w["enabled"] else 0.0,
                    w["current"] if w["enabled"] else [0, 0, 0])
        for k, h in self.handles.items():
            if h["kind"] == "robot":
                p.set_base_pose(c["robot"]["base_pos"], mat_to_quat(rpy_deg_to_mat(c["robot"]["base_rpy"])), teleport=True)
            elif h["kind"] == "junction_box":
                d.mocap_pos[k] = c["junction_box"]["pos"]
            elif h["kind"] == "prop" and h["index"] < len(c["props"]):
                d.mocap_pos[k] = c["props"][h["index"]]["pos"]
                d.mocap_quat[k] = mat_to_quat(rpy_deg_to_mat(c["props"][h["index"]]["rpy"]))
        mujoco.mj_forward(p.model, d)
        self._snapshot()

    def _pull_drags(self):
        """Detect objects the user moved in the viewer and write the new poses into the config."""
        d = self.physics.data
        moved_any = False
        for k, h in self.handles.items():
            pos, quat = d.mocap_pos[k], d.mocap_quat[k]
            lp, lq = self.last_mocap.get(k, (pos, quat))
            if np.allclose(pos, lp, atol=1e-7) and np.allclose(quat, lq, atol=1e-7):
                continue
            moved_any = True
            R = quat_to_mat(quat)
            rpy = mat_to_rpy_deg(R).tolist()
            P = pos.tolist()
            c, kind = self.cfg, h["kind"]
            if kind == "robot":
                c["robot"]["base_pos"], c["robot"]["base_rpy"] = P, rpy
            elif kind == "tray":
                c["tray"]["pos"], c["tray"]["rpy"] = P, rpy
            elif kind == "receptacle":
                c["receptacle"]["pos"], c["receptacle"]["rpy"] = P, rpy
            elif kind == "junction_box":
                c["junction_box"]["pos"] = P
            elif kind == "prop":
                c["props"][h["index"]]["pos"], c["props"][h["index"]]["rpy"] = P, rpy
            elif kind == "anchor":
                a = c["cables"][h["index"]]["anchor"]
                a["pos"] = (pos + R[:, 0] * h["offset"]).tolist()
                a["direction"] = R[:, 0].tolist()
            elif kind == "marker":
                mk, cab = h["marker"], c["cables"][h["index"]]
                if mk["kind"] == "wp":
                    cab["path"][mk["index"]] = P
                elif mk["kind"] == "end":
                    cab["end"] = P
                else:
                    cab["anchor"]["pos"] = P
            self.last_mocap[k] = (pos.copy(), quat.copy())
            self.last_change = time.time()
            if h["structural"]:
                self.dirty_structure = True
        if moved_any:
            self._update_title()
            focus = self.root.focus_get()
            if not isinstance(focus, (ttk.Spinbox, ttk.Entry)):
                self.show_properties()
        return moved_any

    def _select_from_viewer(self):
        sel = self.viewer.perturb.select
        if sel <= 0 or sel == getattr(self, "_last_sel", -1):
            return
        self._last_sel = sel
        m = self.physics.model
        b = sel
        while b > 0 and m.body_mocapid[b] < 0 and m.body_parentid[b] > 0:
            b = int(m.body_parentid[b])
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, sel) or ""
        root = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        iid = None
        if root in ("tray", "receptacle", "junction_box"):
            iid = root
        elif root == "base" or name.startswith(("right_", "gripper", "finger")):
            iid = "robot"
        elif name == "connector":
            iid = "connector"
        else:
            for i, c in enumerate(self.cfg["cables"]):
                if name.startswith(c["name"] + "_") or root.startswith(c["name"] + "_") or f"__{c['name']}__" in root:
                    iid = f"cable:{i}"
            for i, p in enumerate(self.cfg["props"]):
                if root == p["name"]:
                    iid = f"prop:{i}"
        if iid and self.tree.exists(iid):
            self.tree.selection_set(iid)
            self.tree.see(iid)

    def tick(self):
        try:
            if self.physics is not None and self.viewer is not None and self.viewer.is_running():
                with self.viewer.lock():
                    self._pull_drags()
                    self._select_from_viewer()
                    if self.simulate.get():
                        p = self.physics
                        g = p.model.opt.gravity
                        for _ in range(10):
                            _, R = p.base_pose()     # gravity in the (possibly tilted) base frame
                            p.set_arm_command(self.ready_q, self.kin.gravity_torque(p.arm_q(), R.T @ g, p.net_mass(p.model.opt.density)))
                            mujoco.mj_step(p.model, p.data)
                self.viewer.sync()
            if (self.dirty_structure and self.auto_rebuild.get() and time.time() - self.last_change > 0.8
                    and not self.busy and (self.viewer is None or self.viewer.perturb.active == 0)):
                self.rebuild()
        except Exception as exc:  # never let the UI loop die
            self.status.set(f"{type(exc).__name__}: {exc}")
        self.root.after(30, self.tick)

    # ================================================================== file / checks
    def save(self, path: Path | None = None):
        if not self._validate_cfg():
            return
        path = Path(path) if path else self.cfg_path
        save_scene(self.cfg, path)
        self.cfg_path = path
        self.saved_cfg = copy.deepcopy(self.cfg)
        try:
            # config/scene.yaml -> model/ (used by default everywhere); any other scene -> model_eval/<name>/
            # (used with --scene), so editing a standard scene never overwrites the main model
            out = MODEL_DIR if path.resolve() == Path(SCENE_YAML).resolve() else ROOT / "model_eval" / path.stem
            build_scene(self.cfg, out_dir=out)
            self.status.set(f"Saved {path} and built {out}")
        except Exception as exc:
            messagebox.showerror("Saved, but build failed", str(exc))
        self._update_title()

    def save_as(self):
        f = filedialog.asksaveasfilename(initialdir=str(self.cfg_path.parent), defaultextension=".yaml",
                                         filetypes=[("YAML", "*.yaml")])
        if f:
            self.save(Path(f))

    def reload(self):
        if self.cfg != self.saved_cfg and not messagebox.askyesno("Reload", "Discard unsaved changes?"):
            return
        self.cfg, err = self._load(self.cfg_path)
        self.saved_cfg = copy.deepcopy(self.cfg)
        if err:
            messagebox.showwarning("Scene has invalid values", err)
        self.rebuild()

    def _run_in_thread(self, title, fn):
        if self.busy:
            return
        self.busy = True
        win = tk.Toplevel(self.root)
        win.title(title)
        txt = tk.Text(win, width=110, height=30, font=("Consolas", 9))
        txt.pack(fill="both", expand=True)
        txt.insert("end", "running ...\n")

        def work():
            try:
                lines = fn()
            except Exception as exc:
                lines = [f"ERROR: {type(exc).__name__}: {exc}"]

            def show():
                txt.delete("1.0", "end")
                txt.insert("end", "\n".join(lines))
                self.busy = False
            self.root.after(0, show)
        threading.Thread(target=work, daemon=True).start()

    def validate(self):
        if self.dirty_structure:
            self.rebuild()
        from sim.checks import physics_checks, static_checks
        from sim.env import CableInsertionEnv

        def fn():
            env = CableInsertionEnv(model_dir=WORK_DIR)   # separate model instance, safe in a thread
            env.reset(seed=0)
            return [c.line() for c in static_checks(env) + physics_checks(env)]
        self._run_in_thread("Validation", fn)

    def test_episode(self):
        if self.dirty_structure:
            self.rebuild()
        from sim.env import CableInsertionEnv

        def fn():
            env = CableInsertionEnv(model_dir=WORK_DIR)
            env.reset(seed=0)
            lines = []
            while True:
                _, _, term, trunc, info = env.step(np.zeros(env.action_space.shape))
                if term or trunc:
                    break
            lines += env.controller.events
            lines.append("")
            lines.append("SUCCESS" if info["success"] else f"FAILURE: {info['failure_reason']}")
            lines.append(f"t={info['t']:.1f}s depth={info['gt_tip_depth']*1000:.1f}mm lateral={info['gt_lateral']*1000:.2f}mm "
                         f"angle={info['gt_angle_deg']:.2f}deg max penetration={info['max_penetration']*1000:.2f}mm")
            return lines
        self._run_in_thread("Baseline episode (oracle 3-D, nominal)", fn)

    def camera_views(self):
        """Render both plug-in cameras with ground-truth keypoints (needs OpenCV)."""
        try:
            import base64
            import cv2
            from sim.perception import GroundTruthLabeler
            p = self.physics
            lab = GroundTruthLabeler(p)
            win = tk.Toplevel(self.root)
            win.title("Camera views (ground-truth keypoints: green=connector, red=receptacle)")
            win._imgs = []
            for cam in ("hull_camera", "wrist_camera"):
                cm = lab.cameras[cam]
                r = mujoco.Renderer(p.model, cm.height, cm.width)
                with self.viewer.lock():
                    r.update_scene(p.data, camera=cam)
                    labels = lab.label(cam)
                img = np.ascontiguousarray(r.render()[:, :, ::-1])
                r.close()
                for name, col in (("connector", (0, 255, 0)), ("receptacle", (0, 0, 255))):
                    o = labels.objects[name]
                    for (u, v), vis, inside in zip(o.keypoints_px, o.keypoints_visible, o.in_image):
                        if inside:
                            cv2.circle(img, (int(u), int(v)), 4 if vis else 2, col, -1 if vis else 1)
                ok, png = cv2.imencode(".png", img)
                ph = tk.PhotoImage(data=base64.b64encode(png.tobytes()))
                win._imgs.append(ph)
                ttk.Label(win, text=cam).pack()
                ttk.Label(win, image=ph).pack()
        except Exception as exc:
            messagebox.showinfo("Camera views", f"Offscreen rendering unavailable here ({exc}).\n"
                                "Use the viewer's camera list (Rendering panel) to look through the cameras.")

    def on_close(self):
        if self.cfg != self.saved_cfg and messagebox.askyesno("Unsaved changes", "Save before closing?"):
            self.save()
        if self.viewer is not None:
            try:
                self.viewer.close()
            except Exception:
                pass
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=SCENE_YAML)
    args = ap.parse_args()
    Editor(args.config).run()
    # Leave without tearing down OpenGL contexts from several threads (some drivers crash on that).
    import os
    os._exit(0)


if __name__ == "__main__":
    main()
