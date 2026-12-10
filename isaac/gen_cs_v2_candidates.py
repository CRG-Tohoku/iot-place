"""CS-v2 candidate generation (pxr + numpy, no Kit). Produces the pose list for
``kit_raycast.py`` and the funnel bookkeeping.

What differs from CS-v1 (PREREGISTRATION section 1, MOUNTING_POLICY.md MP-1):

1. **Seeded sampling.** ``numpy.random.default_rng(--seed)``. The density
   (``--per-mesh 50`` surface samples per attachment mesh before the z filter)
   is CS-v1's ``num_points=10`` times the 5x oversample. The distribution is
   the same as ``util.sample_points_on_mesh``: area-weighted triangle choice
   (every face in GaugeRTF is a triangle, so the original's first-triangle
   simplification is moot) and sqrt-barycentric sampling. The z band is H0
   [21.8, 22.2].
2. **Mounting policy MP-1.** S1 drops every point sampled from a mesh in a
   ``MyGauge<N>`` subtree (by provenance). S2 drops every point within 0.05 m
   of a gauge-assembly AABB.
3. **Point prefilter.** The CS-v1 gauge-frame frustum
   (``filter_points_using_multiple_prims_intersection``) is replaced by
   ``funnel_lib.lossless_point_prefilter``, a necessary condition for V > 0.
   The original filter's mask is recorded for comparison.
4. **D4 fixed.** ``funnel_lib.pose_prefilter_fixed``. The original D4 mask is
   recorded for comparison.

The ray rules are unchanged and are applied later in Kit.
"""
import argparse
import json
import os
import isaac_paths as ip  # noqa: E402  repository-relative paths (env-overridable)
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import funnel_lib as fl  # noqa: E402
import support_lib as sl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=20261128)
ap.add_argument("--per-mesh", type=int, default=50)
ap.add_argument("--band", type=float, nargs=2, default=list(sl.H0))
ap.add_argument("--no-s1", action="store_true")
ap.add_argument("--no-s2", action="store_true")
ap.add_argument("--yaw-step", type=int, default=20)
ap.add_argument("--ray-points", default=ip.work("geometry/gauge_ray_points_seed42.npz"))
ap.add_argument("--out-dir", default=ip.work("cs_v2"))
ap.add_argument("--tag", default="cs_v2")
ap.add_argument("--skip-original-filters", action="store_true")
a = ap.parse_args()
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


stage = fl.open_stage()
from pxr import Usd, UsdGeom  # noqa: E402
import MyRetrievers  # noqa: E402

meshes = MyRetrievers.CollectAttachmentMeshes(stage.GetPrimAtPath("/World/Meshes"))
log(f"{len(meshes)} attachment meshes")
rng = np.random.default_rng(a.seed)
pts, mesh_id = [], []
paths = []
for mi, prim in enumerate(meshes):
    paths.append(str(prim.GetPath()))
    m = UsdGeom.Mesh(prim)
    P = m.GetPointsAttr().Get(); idx = m.GetFaceVertexIndicesAttr().Get(); cnt = m.GetFaceVertexCountsAttr().Get()
    if not P or not idx or not cnt:
        continue
    P = np.asarray(P, dtype=np.float64); idx = np.asarray(idx); cnt = np.asarray(cnt)
    if not np.all(cnt == 3):  # fan-triangulate (GaugeRTF: all triangles)
        tri, off = [], 0
        for c in cnt:
            f = idx[off:off + c]; off += c
            tri += [(f[0], f[k], f[k + 1]) for k in range(1, c - 1)]
        tri = np.asarray(tri)
    else:
        tri = idx.reshape(-1, 3)
    A = P[tri[:, 0]]; B = P[tri[:, 1]]; C = P[tri[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1)
    tot = area.sum()
    if not tot > 0:
        continue
    k = rng.choice(len(tri), size=a.per_mesh, p=area / tot)
    r1 = rng.random(a.per_mesh); r2 = rng.random(a.per_mesh)
    s = np.sqrt(r1)
    loc = (1 - s)[:, None] * A[k] + (s * (1 - r2))[:, None] * B[k] + (s * r2)[:, None] * C[k]
    M = np.array(prim and UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    w = np.c_[loc, np.ones(len(loc))] @ M          # Gf row-vector convention
    pts.append(w[:, :3] / w[:, 3:4]); mesh_id.append(np.full(len(loc), mi))
raw = np.concatenate(pts); mesh_id = np.concatenate(mesh_id)
log(f"raw samples {len(raw)}")
funnel = {"tag": a.tag, "seed": a.seed, "per_mesh_samples": a.per_mesh, "band": a.band,
          "n_attachment_meshes": len(meshes), "raw_samples": int(len(raw))}

zb = (raw[:, 2] >= a.band[0]) & (raw[:, 2] <= a.band[1])
funnel["after_height_band"] = int(zb.sum())
is_gauge_mesh = np.array(["/MyGauge" in p for p in paths])[mesh_id]
geo = sl.load_geometry()
flags = sl.mount_flags(raw[zb], geo)
s1 = np.zeros(len(raw), bool); s1[zb] = True
s1 &= ~is_gauge_mesh if not a.no_s1 else True
funnel["after_S1_no_gauge_assembly"] = int(s1.sum())
ko = np.zeros(len(raw), bool); ko[np.flatnonzero(zb)] = flags["in_keepout"]
s2 = s1 & (~ko if not a.no_s2 else True)
funnel["after_S2_keepout_5cm"] = int(s2.sum())
funnel["n_in_band_on_gauge_meshes_provenance"] = int((zb & is_gauge_mesh).sum())
funnel["n_in_band_on_assembly_geometric"] = int(flags["on_assembly"].sum())

rp = np.load(a.ray_points)["points"]
adm = raw[s2]
kp, per_g = fl.lossless_point_prefilter(adm, rp, geo["display_centers"], geo["dial_normals"])
funnel["after_point_prefilter_lossless"] = int(kp.sum())
if not a.skip_original_filters:
    mo = fl.original_point_filter(adm)
    funnel["original_point_filter_would_keep"] = int(mo.sum())
    funnel["original_and_lossless"] = int((mo & kp).sum())
pts_f = adm[kp]
upos = np.unique(pts_f, axis=0)
funnel["unique_positions"] = int(len(upos))

yaw_list = np.arange(0, 360, a.yaw_step, dtype=np.float64)
pos = np.repeat(pts_f, len(yaw_list), axis=0)
yaws = np.tile(yaw_list, len(pts_f))
funnel["poses_generated"] = int(len(pos))
keep, gmask = fl.pose_prefilter_fixed(pos, yaws, rp, geo["display_centers"], geo["dial_normals"])
funnel["after_pose_prefilter_D4fixed"] = int(keep.sum())
if not a.skip_original_filters:
    _, _, korig, _ = fl.original_pose_filter(pts_f, a.yaw_step)
    funnel["original_D4_pose_filter_would_keep"] = int(korig.sum())
    funnel["D4fixed_and_original"] = int((korig & keep).sum())
os.makedirs(a.out_dir, exist_ok=True)
src_pt = np.repeat(np.flatnonzero(s2)[kp], len(yaw_list))
np.savez_compressed(f"{a.out_dir}/{a.tag}_poses.npz", positions=pos[keep], yaws=yaws[keep],
                    pitches=np.zeros(int(keep.sum())), src_index=np.flatnonzero(keep),
                    mask=gmask[keep], src_raw_index=src_pt[keep])
np.savez_compressed(f"{a.out_dir}/{a.tag}_raw_samples.npz", raw=raw, mesh_id=mesh_id,
                    mesh_paths=np.array(paths), in_band=zb, s1=s1, s2=s2)
json.dump(funnel, open(f"{a.out_dir}/{a.tag}_funnel.json", "w"), indent=1)
log(json.dumps(funnel, indent=1))
