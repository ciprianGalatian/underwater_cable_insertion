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

"""Camera-space perception: simulated perfect detector -> controller-side pose estimation."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .geometry import inv_T, make_T

MJ_TO_CV = np.diag([1.0, -1.0, -1.0])  # MuJoCo camera (-z forward, +y up) -> OpenCV (z forward, y down)
TRACKED_OBJECTS = ("connector", "receptacle", "tray")


@dataclass
class CameraModel:
    name: str
    width: int
    height: int
    fovy_deg: float

    @property
    def K(self) -> np.ndarray:
        f = 0.5 * self.height / math.tan(math.radians(self.fovy_deg) / 2.0)
        return np.array([[f, 0.0, self.width / 2.0], [0.0, f, self.height / 2.0], [0.0, 0.0, 1.0]])


@dataclass
class ObjectLabel:
    name: str
    T_cam_obj: np.ndarray            # 4x4, OpenCV camera frame
    keypoints_px: np.ndarray         # (N, 2)
    keypoints_depth: np.ndarray      # (N,)
    keypoints_visible: np.ndarray    # (N,) bool
    in_image: np.ndarray             # (N,) bool
    bbox_px: list | None             # [u_min, v_min, u_max, v_max] of visible keypoints
    visible_fraction: float

    def to_json(self) -> dict:
        return {
            "T_cam_obj": self.T_cam_obj.round(6).tolist(),
            "keypoints_px": self.keypoints_px.round(2).tolist(),
            "keypoints_depth": self.keypoints_depth.round(5).tolist(),
            "keypoints_visible": self.keypoints_visible.astype(int).tolist(),
            "bbox_px": None if self.bbox_px is None else [round(float(v), 2) for v in self.bbox_px],
            "visible_fraction": round(float(self.visible_fraction), 4),
        }


@dataclass
class FrameLabels:
    camera: str
    time: float
    K: np.ndarray
    T_world_cam: np.ndarray          # privileged (for dataset/debug only)
    objects: dict = field(default_factory=dict)
    cables: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {"camera": self.camera, "time": round(self.time, 5), "K": self.K.round(4).tolist(),
                "objects": {k: v.to_json() for k, v in self.objects.items()},
                "cables": self.cables}


class GroundTruthLabeler:
    """Computes exact image-space / camera-space labels from the simulator state."""

    def __init__(self, physics, ray_tolerance: float = 0.004):
        self.p = physics
        m = physics.model
        cfg = physics.meta["config"]["cameras"]
        self.cameras = {n: CameraModel(n, int(cfg[n]["resolution"][0]), int(cfg[n]["resolution"][1]),
                                       float(cfg[n]["fovy"])) for n in physics.cam_ids}
        meta = physics.meta
        self.obj_bodies = {"connector": physics.connector_bid, "receptacle": physics.receptacle_bid,
                           "tray": physics.tray_bid}
        self.keypoints = {
            "connector": np.array(meta["connector"]["keypoints_local"], float),
            "receptacle": np.array(meta["receptacle"]["keypoints_local"], float),
            "tray": np.array(meta["tray"]["keypoints_local"], float),
        }
        # Ray casting only "sees" what a camera renders: geom groups 0-2 (visual meshes + scene)
        self.geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
        self.tol = ray_tolerance
        self._geomid = np.zeros(1, dtype=np.int32)
        # subtree of each tracked body (connector has no children; fine for others too)
        self.body_root = {k: b for k, b in self.obj_bodies.items()}
        self.cable_bodies = {c["name"]: [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in c["bodies"]]
                             for c in meta["cables"]}
        self.cable_last_len = {c["name"]: float(np.linalg.norm(np.diff(np.array(c["nodes"])[-2:], axis=0)))
                               for c in meta["cables"]}

    def T_world_cam_cv(self, cam: str) -> np.ndarray:
        pos, rot = self.p.camera_pose(cam)
        return make_T(rot @ MJ_TO_CV, pos)

    def _visible(self, cam_pos, pts_world, body_id) -> np.ndarray:
        m, d = self.p.model, self.p.data
        vis = np.zeros(len(pts_world), dtype=bool)
        for i, p in enumerate(pts_world):
            v = p - cam_pos
            dist = float(np.linalg.norm(v))
            hit = mujoco.mj_ray(m, d, cam_pos, v / dist, self.geomgroup, 1, -1, self._geomid)
            if hit < 0 or hit >= dist - self.tol:
                vis[i] = True
            elif self._geomid[0] >= 0 and int(m.geom_bodyid[self._geomid[0]]) == body_id and hit >= dist - 0.03:
                vis[i] = True  # first hit is the object itself, right next to the keypoint
        return vis

    def _project(self, cam: CameraModel, pts_cam: np.ndarray):
        z = pts_cam[:, 2]
        uv = (pts_cam[:, :2] / np.maximum(z[:, None], 1e-9)) @ cam.K[:2, :2].T + cam.K[:2, 2]
        inside = (z > 0.01) & (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
        return uv, z, inside

    def label(self, cam_name: str, objects=TRACKED_OBJECTS, with_cables: bool = False,
              check_occlusion: bool = True) -> FrameLabels:
        cam = self.cameras[cam_name]
        t_wc = self.T_world_cam_cv(cam_name)
        t_cw = inv_T(t_wc)
        cam_pos = t_wc[:3, 3]
        out = FrameLabels(cam_name, float(self.p.data.time), cam.K, t_wc)
        for name in objects:
            b = self.obj_bodies[name]
            if b < 0:
                continue
            pos, rot = self.p.body_pose(b)
            t_wo = make_T(rot, pos)
            kp_w = self.keypoints[name] @ rot.T + pos
            kp_c = kp_w @ t_cw[:3, :3].T + t_cw[:3, 3]
            uv, z, inside = self._project(cam, kp_c)
            vis = inside.copy()
            if check_occlusion and inside.any():
                vis[inside] = self._visible(cam_pos, kp_w[inside], b)
            bbox = None
            if vis.any():
                bbox = [*uv[vis].min(axis=0), *uv[vis].max(axis=0)]
            out.objects[name] = ObjectLabel(name, t_cw @ t_wo, uv, z, vis, inside, bbox, float(vis.mean()))
        if with_cables:
            d = self.p.data
            for cname, bodies in self.cable_bodies.items():
                nodes = [d.xpos[b] for b in bodies]
                last = bodies[-1]
                nodes.append(d.xpos[last] + d.xmat[last].reshape(3, 3)[:, 0] * self.cable_last_len[cname])
                nodes = np.array(nodes)
                nc = nodes @ t_cw[:3, :3].T + t_cw[:3, 3]
                uv, z, inside = self._project(cam, nc)
                out.cables[cname] = {"centerline_px": uv.round(2).tolist(), "depth": z.round(4).tolist(),
                                     "in_image": inside.astype(int).tolist()}
        return out


# detector
@dataclass
class Detection:
    """Output of the (simulated) vision model for one object in one frame: pixels only, no pose."""
    name: str
    camera: str
    time: float
    bbox_px: list                    # [u_min, v_min, u_max, v_max]
    keypoints_px: np.ndarray         # (N, 2) in the order of the object's model keypoints
    keypoints_visible: np.ndarray    # (N,) bool: detected keypoints

    @property
    def n_visible(self) -> int:
        return int(self.keypoints_visible.sum())


class PerfectDetector:
    """Ideal object detector + keypoint network:"""

    def detect(self, labels: FrameLabels, objects=("connector", "receptacle")) -> dict:
        out = {}
        for name in objects:
            lab = labels.objects.get(name)
            if lab is None or lab.bbox_px is None or not lab.keypoints_visible.any():
                continue
            out[name] = Detection(name, labels.camera, labels.time, list(lab.bbox_px),
                                  lab.keypoints_px.copy(), lab.keypoints_visible.copy())
        return out


# estimators
@dataclass
class PoseEstimate:
    T_cam_obj: np.ndarray
    camera: str
    time: float
    n_keypoints: int
    reprojection_px: float = 0.0


class KeypointPnPEstimator:
    """Controller-side pose estimation from a Detection:"""

    def __init__(self, keypoints_local: dict, sigma_px: float = 0.0, keypoint_dropout: float = 0.0,
                 frame_dropout: float = 0.0, min_keypoints: int = 4, max_reprojection_px: float = 3.0):
        import cv2  # noqa: F401  (fail early if OpenCV is missing)
        self.kp = keypoints_local
        self.sigma_px = sigma_px
        self.kp_drop = keypoint_dropout
        self.frame_drop = frame_dropout
        self.min_keypoints = max(4, int(min_keypoints))
        self.max_reproj = max_reprojection_px

    def reset(self, rng: np.random.Generator):
        pass

    def estimate(self, det: Detection | None, K: np.ndarray, rng: np.random.Generator | None = None) -> PoseEstimate | None:
        import cv2
        if det is None:
            return None
        rng = rng if rng is not None else np.random.default_rng()
        if self.frame_drop > 0 and rng.random() < self.frame_drop:
            return None
        sel = det.keypoints_visible.copy()
        if self.kp_drop > 0:
            sel &= rng.random(len(sel)) >= self.kp_drop
        n = int(sel.sum())
        if n < self.min_keypoints:
            return None
        obj = self.kp[det.name][sel].astype(np.float64)
        img = det.keypoints_px[sel].astype(np.float64)
        if self.sigma_px > 0:
            img = img + rng.normal(0.0, self.sigma_px, size=img.shape)
        # Coplanar keypoints (e.g. only one face of the housing visible) have a two-fold pose ambiguity:
        # take both IPPE solutions and keep the one that reprojects best. Otherwise global SQPnP.
        # Both are refined with Levenberg-Marquardt.
        c = obj - obj.mean(axis=0)
        planar = np.linalg.svd(c, compute_uv=False)[-1] < 1e-4 * max(1.0, n)
        cands = []
        if planar:
            res = cv2.solvePnPGeneric(obj, img, K, None, flags=cv2.SOLVEPNP_IPPE)
            if res[0]:
                cands = list(zip(res[1], res[2]))
        else:
            flag = getattr(cv2, "SOLVEPNP_SQPNP", cv2.SOLVEPNP_EPNP)
            ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, flags=flag)
            if ok:
                cands = [(rvec, tvec)]
        best = None
        for rvec, tvec in cands:
            rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, None, rvec, tvec)
            proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
            e = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
            if float(np.ravel(tvec)[2]) > 0 and (best is None or e < best[0]):
                best = (e, rvec, tvec)
        if best is None:
            return None
        err, rvec, tvec = best
        if not np.isfinite(err) or err > self.max_reproj + 3.0 * self.sigma_px or float(np.ravel(tvec)[2]) <= 0:
            return None
        r, _ = cv2.Rodrigues(rvec)
        return PoseEstimate(make_T(r, tvec.ravel()), det.camera, det.time, n, err)
