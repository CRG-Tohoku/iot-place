"""CS-v3 pose generation (PREREGISTRATION §9 ORC-D5), pxr + numpy, no Kit.

CS-v3 is CS-v2 with the ray origin displaced by s along the outward normal of
the sampled triangle.

1. **Triangle normals.** CS-v2 stored the sampled points but not the triangles
   they came from. Its seeded sampler is replayed here with the same code
   order: the mesh traversal, ``default_rng(20261128)``, and per mesh
   ``choice`` then ``random`` then ``random``. The replay records the chosen
   triangle, and the replayed points are asserted to be bit-identical to
   ``cs_v2_raw_samples.npz``. The normal is the unit world-space
   ``cross(B - A, C - A)`` of that triangle. Its sign is the mesh winding; the
   final sign is decided per pose, in Kit, by the ORC-D5 rule.
2. **Points.** These are the CS-v2 points: the in-band samples that pass S1
   and S2 and the lossless point prefilter (8,495).
3. **Poses.** 18 yaws per point. The D4-fixed pose prefilter is evaluated at
   the *ray origin*. When |n·f| >= 0.1, the origin is p + s·sign(n·f)·n. For
   grazing poses (|n·f| < 0.1) the probe side is only known in Kit, so a pose
   is kept if it passes from either candidate origin. That is a superset, so
   it loses nothing. With s = 0 this is exactly the CS-v2 pose set.

Output: ``<out>/cs_v3_s<s>_poses.npz``, with the keys kit_raycast reads,
including ``normals`` and ``mount_paths``.
"""
import argparse
import json
import os
import isaac_paths as ip  # noqa: E402  repository-relative paths (env-overridable)
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import funnel_lib as fl  # noqa: E402
import support_lib as sl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--s", type=float, required=True)
ap.add_argument("--out-dir", default=ip.work("cs_v3"))
a = ap.parse_args()
R = ip.WORK
SEED, PER_MESH = 20261128, 12

stage = fl.open_stage()
from pxr import Usd, UsdGeom  # noqa: E402
import MyRetrievers  # noqa: E402

meshes = MyRetrievers.CollectAttachmentMeshes(stage.GetPrimAtPath("/World/Meshes"))
rng = np.random.default_rng(SEED)
pts, nrm = [], []
for mi, prim in enumerate(meshes):  # verbatim CS-v2 sampling order and arithmetic
    m = UsdGeom.Mesh(prim)
    P = m.GetPointsAttr().Get(); idx = m.GetFaceVertexIndicesAttr().Get(); cnt = m.GetFaceVertexCountsAttr().Get()
    if not P or not idx or not cnt:
        continue
    P = np.asarray(P, dtype=np.float64); idx = np.asarray(idx); cnt = np.asarray(cnt)
    assert np.all(cnt == 3)
    tri = idx.reshape(-1, 3)
    A = P[tri[:, 0]]; B = P[tri[:, 1]]; C = P[tri[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1)
    tot = area.sum()
    if not tot > 0:
        continue
    k = rng.choice(len(tri), size=PER_MESH, p=area / tot)
    r1 = rng.random(PER_MESH); r2 = rng.random(PER_MESH)
    s_ = np.sqrt(r1)
    loc = (1 - s_)[:, None] * A[k] + (s_ * (1 - r2))[:, None] * B[k] + (s_ * r2)[:, None] * C[k]
    M = np.array(prim and UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    w = np.c_[loc, np.ones(len(loc))] @ M
    pts.append(w[:, :3] / w[:, 3:4])
    WA = (np.c_[A[k], np.ones(len(k))] @ M)[:, :3]; WB = (np.c_[B[k], np.ones(len(k))] @ M)[:, :3]
    WC = (np.c_[C[k], np.ones(len(k))] @ M)[:, :3]
    n = np.cross(WB - WA, WC - WA)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    nrm.append(np.where(ln > 0, n / np.where(ln > 0, ln, 1), np.nan))
raw = np.concatenate(pts); nrm = np.concatenate(nrm)
ref = np.load(f"{R}/cs_v2/cs_v2_raw_samples.npz")
assert np.array_equal(raw, ref["raw"]), "replay of the CS-v2 sampler is not bit-identical"
s2 = ref["s2"]
geo = sl.load_geometry()
rp = np.load(f"{R}/geometry/gauge_ray_points_seed42.npz")["points"]
kp, _ = fl.lossless_point_prefilter(raw[s2], rp, geo["display_centers"], geo["dial_normals"])
ridx = np.flatnonzero(s2)[kp]
assert len(ridx) == 8495
pts_f, n_f = raw[ridx], nrm[ridx]
mpaths = np.array([str(p) for p in ref["mesh_paths"]])[ref["mesh_id"][ridx]]
n_degenerate = int(np.isnan(n_f).any(1).sum())
yaw_list = np.arange(0, 360, 20, dtype=np.float64)
pos = np.repeat(pts_f, 18, 0); yaws = np.tile(yaw_list, len(pts_f)); nn = np.repeat(n_f, 18, 0)
mp = np.repeat(mpaths, 18); src = np.repeat(ridx, 18)
y = np.radians(yaws); F = np.stack([np.sin(y), np.cos(y), 0 * y], 1)
d = np.nan_to_num((nn * F).sum(1))
graz = np.abs(d) < 0.1
sg = np.where(d >= 0, 1.0, -1.0)
o1 = pos + a.s * sg[:, None] * np.nan_to_num(nn)
o2 = pos - a.s * sg[:, None] * np.nan_to_num(nn)
k1, m1 = fl.pose_prefilter_fixed(o1, yaws, rp, geo["display_centers"], geo["dial_normals"])
k2, m2 = fl.pose_prefilter_fixed(o2, yaws, rp, geo["display_centers"], geo["dial_normals"])
keep = k1 | (graz & k2)
mask = m1 | (graz[:, None] & m2)
os.makedirs(a.out_dir, exist_ok=True)
tag = f"cs_v3_s{a.s:g}"
np.savez_compressed(f"{a.out_dir}/{tag}_poses.npz", positions=pos[keep], yaws=yaws[keep], pitches=np.zeros(int(keep.sum())),
                    normals=np.nan_to_num(nn[keep]), mount_paths=mp[keep], mask=mask[keep], src_raw_index=src[keep],
                    grazing=graz[keep])
info = {"s_m": a.s, "replay_bit_identical_to_cs_v2": True, "points": int(len(pts_f)), "degenerate_normals": n_degenerate,
        "poses_generated": int(len(pos)), "poses_after_prefilter_at_origin": int(keep.sum()),
        "grazing_poses_kept": int((graz & keep).sum())}
if a.s == 0:
    P2 = np.load(f"{R}/cs_v2/cs_v2_poses.npz")
    info["s0_pose_set_equals_cs_v2"] = bool(np.array_equal(P2["positions"], pos[keep]) and np.array_equal(P2["yaws"], yaws[keep]))
json.dump(info, open(f"{a.out_dir}/{tag}_gen.json", "w"), indent=1)
print(json.dumps(info))
