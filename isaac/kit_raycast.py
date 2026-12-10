"""WP4 Kit raycast script: per-(pose, gauge) dial-ray hit counts under the
CS-v1 ray rules, for an arbitrary list of poses.

The ray rule is **unchanged**: every count comes from
``util.is_gauge_readable_ray``.  That means 10 area-weighted dial points per
gauge, a 60 deg / 16:9 / 0.1-2.0 m frustum, and a point counts only if the
first PhysX hit is ``<g>/Gauge/Center/mesh_Display`` or ``mesh_Pointer``.

The physics setup copies ``gauge_exp_4.py``.  Collision is applied to
``MyRetrievers.CollectAttachmentMeshes(/World/Meshes)``, then there are 100
updates, the stage is attached, and there are 100 more updates.

The rotation is ``util.compute_camera_rotation_y_axis_degree`` (forward
``(sin yaw, cos yaw, 0)``).  Pitch, if given, is a rotation about the
camera-local X axis applied before it: ``R = Rot(X, pitch) * R_yaw``, with
pitch < 0 tilting down.  ``--check-rotation`` verifies this numerically.

Dial points.  ``gauge_exp_4.py`` seeds ``random`` with 42 before Kit starts.
It then samples 10 points per gauge, in MyGauge order, with
``util.get_points_around_prim_surface``.  This script reseeds ``random(42)``
immediately before the same calls. The smoke test (``smoke_compare.py``)
decides whether that reproduces the shipped points exactly. The sampled points
are written to ``--ray-points`` and are reused by every later run, so all WP4
exports share one set of dial points.

Speed-up, lossless: ``is_gauge_readable_ray`` is called only for gauges with
at least one dial point inside a slightly *enlarged* numpy frustum. Every
other gauge has all of its points outside the true frustum, and the function
would return all-False for it without raycasting.

Usage (Isaac env):
  LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1 <isaac python3> kit_raycast.py \
     --poses poses.npz --out counts.npz [--ray-points rp.npz] [--headless]
poses.npz: positions (N,3) float64, yaws (N,) deg, optional pitches (N,) deg.
"""
import argparse
import json
import math
import os
import isaac_paths as ip  # noqa: E402  repository-relative paths (env-overridable)
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))   # repository root; Isaac helpers live next to this file, core modules in src/
sys.path.insert(0, REPO)

ap = argparse.ArgumentParser()
ap.add_argument("--usd", default=ip.USD)
ap.add_argument("--poses", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--ray-points", default=ip.work("geometry/gauge_ray_points_seed42.npz"))
ap.add_argument("--resample-ray-points", action="store_true")
ap.add_argument("--progress", default=None)
ap.add_argument("--checkpoint-every", type=int, default=5000)
ap.add_argument("--check-rotation", action="store_true")
ap.add_argument("--normal-standoff", type=float, default=None,
                help="CS-v3 (PREREGISTRATION ORC-D5): ray origin = surface point + s * outward triangle normal. "
                     "Needs poses npz keys normals, mount_paths. Default None = CS-v1/CS-v2 rule (origin on the surface)")
ap.add_argument("--samepart", action="store_true",
                help="CS-v3-samepart sensitivity (ORC-D6): in the origin check, a hit on any mesh sharing the mount's "
                     "CAD-part parent prim counts as the mount. Default off = preregistered ORC-D5 rule")
ap.add_argument("--own-mount-strict", action="store_true",
                help="CS-v3-strict sensitivity (audit CSV3 C1): a first hit on the mount mesh itself on the origin->surface "
                     "segment (length s-1mm) also blocks (status 3, reason through_own_mount). Default off = ORC-D5 rule")
ap.add_argument("--standoff", type=float, default=0.0,
                help="DIAGNOSTIC ONLY (default 0 = CS-v1/CS-v2 ray rule): move the ray origin this far along the camera forward axis, i.e. a lens standoff from the mount surface")
ap.add_argument("--headless", action="store_true", default=True)
args, _ = ap.parse_known_args()

PROGRESS = args.progress or (args.out + ".progress.txt")
T0 = time.time()


def log(msg):
    line = f"[{time.time() - T0:8.1f}s] {msg}"
    print(line, flush=True)
    with open(PROGRESS, "a") as f:
        f.write(line + "\n")


with open(PROGRESS, "w") as f:
    f.write(f"kit_raycast poses={args.poses} out={args.out}\n")

random.seed(42)
np.random.seed(42)

from isaacsim import SimulationApp  # noqa: E402

kit = SimulationApp(launch_config={"width": 1280, "height": 720, "sync_loads": True,
                                   "headless": True, "renderer": "RayTracedLighting"})
import carb  # noqa: E402
import omni  # noqa: E402
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdUtils  # noqa: E402
from isaacsim.core.utils.extensions import enable_extension  # noqa: E402

enable_extension("omni.physx")
enable_extension("omni.physx.bundle")
kit.update(); kit.update()
import isaac_compat  # noqa: E402

compat = isaac_compat.install()
log(f"isaac_compat: {compat if isinstance(compat, dict) else 'installed'}")

omni.usd.get_context().open_stage(args.usd)
for _ in range(2):
    kit.update()
stage = omni.usd.get_context().get_stage()
log(f"stage opened {args.usd}")

physics_scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
physics_scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
physics_scene.CreateGravityMagnitudeAttr(9.81)
PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath("/World/PhysicsScene")).CreateEnableCCDAttr(True)

import MyRetrievers  # noqa: E402


def apply_collision(prim):
    try:
        if prim.GetTypeName() == "Mesh":
            UsdPhysics.CollisionAPI.Apply(prim).GetCollisionEnabledAttr().Set(True)
        for child in prim.GetChildren():
            apply_collision(child)
    except Exception as exc:  # noqa: BLE001
        carb.log_warn(f"collision failed {prim.GetPath()}: {exc}")


meshes = MyRetrievers.CollectAttachmentMeshes(stage.GetPrimAtPath("/World/Meshes"))
for m in meshes:
    apply_collision(m)
for _ in range(100):
    kit.update()
from omni.physx import get_physx_simulation_interface  # noqa: E402

sim = get_physx_simulation_interface()
sid = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
if sim.get_attached_stage() != sid:
    sim.attach_stage(sid)
else:
    sim.detach_stage(); sim.attach_stage(sid)
for _ in range(100):
    kit.update()
log(f"physics ready: collision on {len(meshes)} attachment meshes")

from util import (compute_camera_rotation_y_axis_degree, get_points_around_prim_surface,  # noqa: E402
                  is_gauge_readable_ray)

gauge_prims = []
i = 0
while stage.GetPrimAtPath(f"/World/Meshes/MyGauge{i}"):
    gauge_prims.append(f"/World/Meshes/MyGauge{i}")
    i += 1

if os.path.exists(args.ray_points) and not args.resample_ray_points:
    rp = np.load(args.ray_points)
    assert [str(x) for x in rp["gauge_paths"]] == gauge_prims
    ray_pts = rp["points"]
    log(f"loaded ray points {args.ray_points} {ray_pts.shape}")
else:
    random.seed(42)
    ray_pts = []
    for g in gauge_prims:
        pts = get_points_around_prim_surface(g + "/Gauge/Center/mesh_Display", margin=0.02)
        ray_pts.append([[float(p[0]), float(p[1]), float(p[2])] for p in pts])
    ray_pts = np.asarray(ray_pts, dtype=np.float64)
    os.makedirs(os.path.dirname(args.ray_points), exist_ok=True)
    np.savez(args.ray_points, gauge_paths=np.array(gauge_prims), points=ray_pts,
             note="random.seed(42) immediately before sampling, util.get_points_around_prim_surface")
    log(f"sampled ray points {ray_pts.shape} -> {args.ray_points}")
ray_pts_gf = [[Gf.Vec3d(*p) for p in pts] for pts in ray_pts]


def rotation_for(yaw, pitch):
    rot, _ = compute_camera_rotation_y_axis_degree(None, float(yaw))
    if pitch:
        rot = Gf.Rotation(Gf.Vec3d(1, 0, 0), float(pitch)) * rot
    return rot


if args.check_rotation:
    worst = 0.0
    for yaw in range(0, 360, 5):
        for pitch in (0.0, -15.0, -30.0):
            r = rotation_for(yaw, pitch)
            f = np.array(r.TransformDir(Gf.Vec3d(0, 0, -1)))
            y, p = math.radians(yaw), math.radians(pitch)
            want = np.array([math.sin(y) * math.cos(p), math.cos(y) * math.cos(p), math.sin(p)])
            worst = max(worst, float(np.abs(f - want).max()))
            up = np.array(r.TransformDir(Gf.Vec3d(0, 1, 0)))
            worst = max(worst, abs(float(np.dot(up, want))))
    log(f"rotation check: max |forward - expected| = {worst:.3e} (pitch<0 = down)")
    with open(args.out + ".rotation_check.json", "w") as fh:
        json.dump({"max_abs_err": worst, "convention": "R = Rot(X,pitch)*Rot(X,90)*Rot(Z,-yaw); "
                   "forward = (sin y cos p, cos y cos p, sin p)"}, fh)

P = np.load(args.poses)
positions = np.asarray(P["positions"], dtype=np.float64)
yaws = np.asarray(P["yaws"], dtype=np.float64)
pitches = np.asarray(P["pitches"], dtype=np.float64) if "pitches" in P.files else np.zeros(len(yaws))
N, G = len(positions), len(gauge_prims)
log(f"{N} poses x {G} gauges")

partial = args.out + ".partial.npz"
counts = np.full((N, G), -1, dtype=np.int16)
start = 0
_resume = None
if os.path.exists(partial):
    pp = np.load(partial)
    if pp["counts"].shape == counts.shape:
        counts = pp["counts"].copy(); start = int(pp["done"])
        _resume = pp
        log(f"resuming at {start}")

NS = args.normal_standoff
if NS is not None:
    normals = np.asarray(P["normals"], dtype=np.float64)
    mount_paths = [str(x) for x in P["mount_paths"]]
    from omni.physx import get_physx_scene_query_interface  # noqa: E402
    _sq = get_physx_scene_query_interface()
origins = np.array(positions, copy=True)
status = np.zeros(N, dtype=np.int8)      # 0 ok, 1 ok via grazing probe, 2 standoff_blocked, 3 through_own_mount (strict only)
nsign = np.zeros(N, dtype=np.int8)
if start > 0 and "origins" in _resume.files:
    origins = _resume["origins"].copy(); status = _resume["status"].copy(); nsign = _resume["nsign"].copy()


def _first_hit(o, d, L):
    h = _sq.raycast_closest(tuple(float(x) for x in o), tuple(float(x) for x in d), float(L), True)
    return (h.get("rigidBody", ""), float(h.get("distance", np.inf))) if h.get("hit", False) else (None, np.inf)


def standoff_origin(k, fwd):
    """ORC-D5: sign rule, 5 cm probe for grazing views, validity check."""
    p = positions[k]; n = normals[k]
    if NS == 0:
        return p, 0, 1
    d = float(n @ fwd)
    st = 0
    if abs(d) >= 0.1:
        sg = 1 if d >= 0 else -1
    else:
        st = 1
        dist = {}
        for sg_ in (1, -1):
            body, dd = _first_hit(p + 0.001 * sg_ * n, sg_ * n, 0.05)
            dist[sg_] = dd
        sg = 1 if dist[1] >= dist[-1] else -1
    o = p + NS * sg * n
    L = max(NS - 0.001, 0.0)
    start_pt, travelled = o.copy(), 0.0
    for _ in range(16):   # samepart: step past same-part hits so an other-part obstacle behind them is still found
        body, dd = _first_hit(start_pt, -sg * n, L - travelled)
        if body is None:
            return o, st, sg
        if body == mount_paths[k]:
            return (o, 3, sg) if args.own_mount_strict else (o, st, sg)
        if not (args.samepart and body.rsplit("/", 1)[0] == mount_paths[k].rsplit("/", 1)[0]):
            return o, 2, sg
        step = dd + 1e-4
        travelled += step; start_pt = start_pt - sg * n * step
        if travelled >= L:
            return o, st, sg
    return o, st, sg


tan_y = math.tan(math.radians(30.0)) * 1.01
tan_x = tan_y * 16.0 / 9.0
import builtins  # noqa: E402
_print = builtins.print
n_called = 0
for k in range(start, N):
    rot = rotation_for(yaws[k], pitches[k])
    fwd = np.array(rot.TransformDir(Gf.Vec3d(0, 0, -1)))
    up = np.array(rot.TransformDir(Gf.Vec3d(0, 1, 0)))
    rt = np.array(rot.TransformDir(Gf.Vec3d(1, 0, 0)))
    if NS is not None:
        o_k, status[k], nsign[k] = standoff_origin(k, fwd)
        origins[k] = o_k
        if status[k] >= 2:
            counts[k] = 0
            continue
    else:
        origins[k] = positions[k] + args.standoff * fwd
    v = ray_pts - origins[k]   # (G,10,3)
    z = v @ fwd; x = v @ rt; yv = v @ up
    inside = (z >= 0.1 - 0.01) & (z <= 2.0 + 0.01) & (np.abs(x) <= z * tan_x + 1e-3) & (np.abs(yv) <= z * tan_y + 1e-3)
    row = np.zeros(G, dtype=np.int16)
    cam = Gf.Vec3d(*origins[k])
    for j in np.flatnonzero(inside.any(axis=1)):
        builtins.print = lambda *a, **kw: None
        try:
            m = is_gauge_readable_ray(cam, ray_pts_gf[j], gauge_prims[j], rot, debug=False)
        finally:
            builtins.print = _print
        row[j] = int(np.sum(m))
        n_called += 1
    counts[k] = row
    if (k + 1) % args.checkpoint_every == 0 or k + 1 == N:
        np.savez(partial, counts=counts, done=k + 1, origins=origins, status=status, nsign=nsign)
        log(f"{k + 1}/{N} poses, {n_called} gauge raycast calls")

np.savez_compressed(args.out, counts=counts, standoff_m=np.float64(args.standoff),
                    normal_standoff_m=np.float64(-1 if NS is None else NS), origins=origins, status=status, nsign=nsign, positions=positions, yaws=yaws, pitches=pitches,
                    gauge_paths=np.array(gauge_prims), n_ray_points=np.int64(ray_pts.shape[1]),
                    ray_points=ray_pts)
if os.path.exists(partial):
    os.remove(partial)
log(f"DONE -> {args.out}")
kit.close()
