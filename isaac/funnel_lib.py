"""Kit-free candidate funnel (pxr + numpy only).

``prim_frustum`` imports ``omni`` only so that it can call
``omni.usd.get_context().get_stage()``. This module installs a stub that
returns a pxr stage opened directly, and then calls the **unmodified**
``prim_frustum`` filters. The CS-v1 point and pose prefilters, including the
D4 orientation mask, therefore run outside Isaac Sim with the exact original
code.

It also provides the CS-v2 replacements:

* ``lossless_point_prefilter``. Keep a mount point only if some dial ray point
  of some gauge could fall inside the frustum of a horizontal camera at that
  point for *some* yaw, and the point is in front of that gauge's dial plane.
  This is a necessary condition for V > 0 under the ray rule plus the facing
  test, so it never removes a pose the raycast could accept.
* ``pose_prefilter_fixed`` (the D4 fix). Keep a pose only if some gauge has at
  least one dial ray point inside the pose's frustum *and* the camera is in
  front of that gauge's dial plane, using the mesh-derived dial normal.
"""
from __future__ import annotations

import math
import os
import isaac_paths as ip  # noqa: E402  repository-relative paths (env-overridable)
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))   # repository root; Isaac helpers live next to this file, core modules in src/
if REPO not in sys.path:
    sys.path.insert(0, REPO)

USD = ip.USD
FOV_Y, ASPECT, NEAR, FAR = 60.0, 16.0 / 9.0, 0.1, 2.0
TAN_Y = math.tan(math.radians(FOV_Y / 2))
TAN_X = TAN_Y * ASPECT

_STAGE = None


def open_stage(path=USD):
    """Open the stage once and install an ``omni.usd`` stub that returns it."""
    global _STAGE
    from pxr import Usd
    if _STAGE is None:
        _STAGE = Usd.Stage.Open(path)
        omni = sys.modules.get("omni") or types.ModuleType("omni")
        usd = types.ModuleType("omni.usd")

        class _Ctx:
            def get_stage(self):
                return _STAGE

        usd.get_context = lambda: _Ctx()
        omni.usd = usd
        sys.modules["omni"] = omni
        sys.modules["omni.usd"] = usd
    return _STAGE


def gauge_prims(stage):
    out, i = [], 0
    while stage.GetPrimAtPath(f"/World/Meshes/MyGauge{i}"):
        out.append(f"/World/Meshes/MyGauge{i}")
        i += 1
    return out


def original_point_filter(points):
    """CS-v1 point prefilter (gauge_exp_4.py:301-314), the original code."""
    stage = open_stage()
    import prim_frustum as pf
    res = pf.filter_points_using_multiple_prims_intersection(
        points_world=np.asarray(points, dtype=np.float64), prims=gauge_prims(stage),
        fov_y_deg=FOV_Y, aspect=ASPECT, near=NEAR, far=FAR, draw_frustums=False)
    return res["mask"]


def original_pose_filter(points, yaw_step=20):
    """CS-v1 pose generation and prefilter (get_candidate_cameras_around plus
    filter_cameras_using_multiple_prims_intersection, D4 included), the original
    code. Returns positions, yaws, keep mask and per-gauge mask."""
    stage = open_stage()
    from pxr import Gf
    import prim_frustum as pf

    def rot(yaw):  # util.compute_camera_rotation_y_axis_degree, verbatim
        r = Gf.Rotation(Gf.Vec3d(1, 0, 0), 90.0) * Gf.Rotation(Gf.Vec3d(0, 0, 1), -float(yaw))
        return r, [0, float(yaw), 90]

    cams = []
    for p in points:
        pd = Gf.Vec3d(tuple(float(x) for x in p))
        for yaw in range(0, 360, yaw_step):
            r, e = rot(yaw)
            cams.append({"position": pd, "rotation": r, "euler": e})
    kept = pf.filter_cameras_using_multiple_prims_intersection(
        gauge_prims=gauge_prims(stage), cameras=cams, fov_y_deg=FOV_Y, aspect=ASPECT,
        stage=stage, near=NEAR, far=FAR, draw_frustums=False)
    keep_ids = {id(c) for c in kept}
    keep = np.array([id(c) in keep_ids for c in cams])
    masks = np.array([np.asarray(c["mask"], bool) for c in cams])
    pos = np.array([tuple(c["position"]) for c in cams])
    yaws = np.array([c["euler"][1] for c in cams], dtype=np.float64)
    return pos, yaws, keep, masks


# ---------------------------------------------------------------------------
# CS-v2 replacements
# ---------------------------------------------------------------------------

def frustum_counts(positions, yaws, ray_pts, pitches=None):
    """(N, G) number of dial ray points inside each pose's frustum. The
    forward vector follows util.compute_camera_rotation_y_axis_degree; with
    pitch, forward = (sin y cos p, cos y cos p, sin p)."""
    positions = np.asarray(positions, dtype=np.float64)
    y = np.radians(np.asarray(yaws, dtype=np.float64))
    p = np.zeros_like(y) if pitches is None else np.radians(np.asarray(pitches, dtype=np.float64))
    F = np.stack([np.sin(y) * np.cos(p), np.cos(y) * np.cos(p), np.sin(p)], 1)
    Rt = np.stack([np.cos(y), -np.sin(y), np.zeros_like(y)], 1)        # forward x up_world, horizontal
    U = np.cross(Rt, F)
    out = np.zeros((len(positions), ray_pts.shape[0]), dtype=np.int16)
    for s in range(0, len(positions), 4096):
        v = ray_pts[None] - positions[s:s + 4096, None, None]          # n,G,K,3
        z = np.einsum("ngkc,nc->ngk", v, F[s:s + 4096])
        x = np.einsum("ngkc,nc->ngk", v, Rt[s:s + 4096])
        u = np.einsum("ngkc,nc->ngk", v, U[s:s + 4096])
        ins = (z >= NEAR) & (z <= FAR) & (np.abs(x) <= z * TAN_X) & (np.abs(u) <= z * TAN_Y)
        out[s:s + 4096] = ins.sum(-1)
    return out


def front_of(positions, centers, normals):
    """(N, G) bool: the position is strictly in front of each gauge's dial plane."""
    positions = np.asarray(positions, dtype=np.float64)
    return ((positions[:, None, :] - centers[None]) * normals[None]).sum(-1) > 0


def lossless_point_prefilter(points, ray_pts, centers, normals, margin=1e-3):
    """Necessary condition for a horizontal camera at the point to have at least
    one dial point of some front-facing gauge inside its frustum for some yaw.
    For a target at horizontal distance h and height offset dz, the depth along
    the optical axis can be anything in [h*cos(phi_max), h], where
    phi_max = atan(TAN_X). The vertical test needs depth >= |dz|/TAN_Y, and the
    depth must lie in [NEAR, FAR]."""
    P = np.asarray(points, dtype=np.float64)
    front = front_of(P, centers, normals)                               # N,G
    cphi = math.cos(math.atan(TAN_X))
    keep = np.zeros(len(P), bool)
    per_g = np.zeros((len(P), len(centers)), bool)
    for s in range(0, len(P), 4096):
        v = ray_pts[None] - P[s:s + 4096, None, None]                  # n,G,K,3
        h = np.linalg.norm(v[..., :2], axis=-1)
        dz = np.abs(v[..., 2])
        lo = np.maximum(NEAR, dz / TAN_Y)
        ok = (np.minimum(FAR, h) + margin >= np.maximum(lo, h * cphi) - margin) & (h > 0)
        per_g[s:s + 4096] = ok.any(-1)
    per_g &= front
    keep = per_g.any(1)
    return keep, per_g


def pose_prefilter_fixed(positions, yaws, ray_pts, centers, normals, pitches=None):
    """D4 fix: keep a pose if some gauge has >= 1 dial point in the frustum and
    the camera is in front of that gauge's dial plane."""
    fc = frustum_counts(positions, yaws, ray_pts, pitches)
    m = (fc > 0) & front_of(positions, centers, normals)
    return m.any(1), m


def literal_d4_flip_mask(positions, yaws, gauge_root_yaw_deg, centers_bbox, ray_pts=None):
    """For documentation only. This is the *literal* flip of the D4 inequality
    (``angular_diff < 45``) in the original yaw convention, combined with the
    original frustum test on the gauge bbox centre."""
    import prim_frustum as pf
    yw = np.array([pf.wrap_to_180(y) for y in yaws])
    diff = np.abs((yw[:, None] - gauge_root_yaw_deg[None] + 180.0) % 360.0 - 180.0)
    v = centers_bbox[None] - np.asarray(positions)[:, None]
    y = np.radians(yaws)
    F = np.stack([np.sin(y), np.cos(y), 0 * y], 1); Rt = np.stack([np.cos(y), -np.sin(y), 0 * y], 1)
    z = np.einsum("ngc,nc->ng", v, F); x = np.einsum("ngc,nc->ng", v, Rt); u = v[..., 2]
    fr = (z >= NEAR) & (z <= FAR) & (np.abs(x) <= z * TAN_X) & (np.abs(u) <= z * TAN_Y)
    return (fr & (diff < 45.0)).any(1), (fr & (diff > 45.0)).any(1)
