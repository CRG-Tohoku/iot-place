"""Dump gauge-assembly geometry (pxr only, no Kit) for the MP-1 mounting policy.

Writes, per gauge ``/World/Meshes/MyGauge<N>``:
  * the world AABB of the whole assembly subtree (policy rule S2 keep-out),
  * every triangle of every mesh in the subtree (rule S1 on-assembly test),
  * the display centroid and the mesh-derived dial normal (same algorithm as
    ``extract_gauge_geometry.display_normal``).

Run:
  PYTHONPATH=<pxr> python3 dump_gauge_assemblies.py --usd $GAUGERTF_USD \
      --out $IOTPLACE_ISAAC_WORK/geometry/gauge_assemblies.npz
"""
import argparse
import os
import isaac_paths as ip  # noqa: E402  repository-relative paths (env-overridable)
import sys

import numpy as np
from pxr import Gf, Usd, UsdGeom

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))   # repository root; Isaac helpers live next to this file
sys.path.insert(0, REPO)
from extract_gauge_geometry import display_normal  # noqa: E402  (pxr-only module)


def mesh_triangles_world(prim):
    mesh = UsdGeom.Mesh(prim)
    pts = mesh.GetPointsAttr().Get()
    idx = mesh.GetFaceVertexIndicesAttr().Get()
    cnt = mesh.GetFaceVertexCountsAttr().Get()
    if not pts or not idx or not cnt:
        return np.zeros((0, 3, 3))
    xf = mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    wp = np.array([tuple(xf.Transform(Gf.Vec3d(*p))) for p in pts], dtype=np.float64)
    idx = np.asarray(idx)
    tris = []
    off = 0
    for c in cnt:
        f = idx[off:off + c]
        off += c
        for k in range(1, c - 1):
            tris.append((f[0], f[k], f[k + 1]))
    if not tris:
        return np.zeros((0, 3, 3))
    t = np.asarray(tris)
    return wp[t]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--usd", default=ip.USD)
    ap.add_argument("--out", default=ip.work("geometry/gauge_assemblies.npz"))
    a = ap.parse_args()
    st = Usd.Stage.Open(a.usd)
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    paths, aabb_min, aabb_max, disp_c, normals, tri_all, tri_gauge = [], [], [], [], [], [], []
    i = 0
    while st.GetPrimAtPath(f"/World/Meshes/MyGauge{i}"):
        gp = f"/World/Meshes/MyGauge{i}"
        prim = st.GetPrimAtPath(gp)
        r = bc.ComputeWorldBound(prim).ComputeAlignedRange()
        paths.append(gp)
        aabb_min.append(tuple(r.GetMin()))
        aabb_max.append(tuple(r.GetMax()))
        d = st.GetPrimAtPath(gp + "/Gauge/Center/mesh_Display")
        disp_c.append(tuple(bc.ComputeWorldBound(d).ComputeCentroid()))
        n = display_normal(st, bc, gp)
        normals.append(n if n is not None else (np.nan,) * 3)
        for p in Usd.PrimRange(prim):
            if p.IsA(UsdGeom.Mesh):
                t = mesh_triangles_world(p)
                tri_all.append(t)
                tri_gauge.append(np.full(len(t), i))
        i += 1
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(
        a.out, gauge_paths=np.array(paths), aabb_min=np.array(aabb_min),
        aabb_max=np.array(aabb_max), display_centers=np.array(disp_c),
        dial_normals=np.array(normals, dtype=np.float64),
        triangles=np.concatenate(tri_all), triangle_gauge=np.concatenate(tri_gauge),
        floor_z=np.float64(bc.ComputeWorldBound(st.GetPrimAtPath("/World/GroundPlane"))
                           .ComputeAlignedRange().GetMax()[2]))
    print(f"{len(paths)} gauges, {sum(len(t) for t in tri_all)} triangles -> {a.out}")


if __name__ == "__main__":
    main()
