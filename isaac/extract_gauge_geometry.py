"""Dump gauge world positions from the USD stage, once, for offline use.

Opening a USD stage needs ``pxr`` but not a GPU and not Kit, so this runs under
Isaac Sim's interpreter with the USD libs on the path.  See ``run_usd_python.sh``.

The centres feed the field-of-view test in ``iot_selection_data.compute_fov_mask``,
which is what makes a device's yaw meaningful.

With ``--display-normals`` it also writes ``gauge_normals``: the true world normal
of each dial disc, read off the mesh rather than inferred from the gauge root's
yaw.  That is what the hemisphere facing gate needs (a camera behind the display
plane is not reading the gauge), and it is deliberately the *same* algorithm as
``gauge_exp_13_layout_export.display_normal`` so the main scene and the
procedural tier are gated by identical geometry.  Duplicated rather than
imported because ``gauge_exp_13`` is an Isaac Sim entrypoint that boots Kit at
import time, while this module must stay runnable under plain ``pxr``.
"""

import argparse
import os
import isaac_paths as ip  # noqa: E402  repository-relative paths (env-overridable)

import numpy as np
from pxr import Gf, Usd, UsdGeom

DEFAULT_USD = ip.USD
DEFAULT_OUT = os.path.join(ip.CACHE, "gauge_geometry.npz")


def get_prim_world_yaw_deg(stage, prim_path):
    """World-Z Euler component of ``prim_path``'s orientation, in degrees.

    Kit-free equivalent of ``prim_frustum.get_prim_euler_rotation``, which
    needs a live ``omni.usd.get_context()`` stage. Matches the convention
    ``filter_cameras_using_multiple_prims_intersection`` already uses in the
    live pipeline: only the world-Z ("yaw") component of a gauge's authored
    orientation is treated as its facing direction, in the same
    ``(sin yaw, cos yaw, 0)`` convention the camera code uses. Returns
    ``None`` if the prim is missing/invalid.
    """
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        return None
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    local_to_world = xform_cache.GetLocalToWorldTransform(prim)
    rotation = local_to_world.ExtractRotation()
    euler = rotation.Decompose(Gf.Vec3d(1, 0, 0), Gf.Vec3d(0, 1, 0), Gf.Vec3d(0, 0, 1))
    return float(euler[2])


def display_normal(stage, bbox_cache, gauge_path):
    """World normal of ``gauge_path``'s dial disc, pointing out of the face.

    Area-weighted sum of the display mesh's triangle-fan cross products, in
    world space, with the sign fixed by the pointer: the needle sits in *front*
    of the dial, so the normal is flipped if it points away from the pointer's
    centroid.  Returns ``None`` when either the display mesh is missing or its
    winding is degenerate -- callers treat that as "unknown", never as "good",
    and must not gate on it.

    Byte-for-byte the algorithm of ``gauge_exp_13_layout_export.display_normal``;
    see this module's docstring for why it is duplicated.
    """
    disp = stage.GetPrimAtPath(gauge_path + "/Gauge/Center/mesh_Display")
    ptr = stage.GetPrimAtPath(gauge_path + "/Gauge/Center/mesh_Pointer")
    if not (disp and disp.IsValid()):
        return None
    mesh = UsdGeom.Mesh(disp)
    pts = mesh.GetPointsAttr().Get()
    idx = list(mesh.GetFaceVertexIndicesAttr().Get() or [])
    cnt = list(mesh.GetFaceVertexCountsAttr().Get() or [])
    if not pts or not idx or not cnt:
        return None
    xf = mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    wp = np.array([tuple(xf.Transform(Gf.Vec3d(*p))) for p in pts], dtype=np.float64)
    nrm = np.zeros(3)
    off = 0
    for c in cnt:
        f = idx[off:off + c]
        off += c
        for k in range(1, c - 1):
            nrm += np.cross(wp[f[k]] - wp[f[0]], wp[f[k + 1]] - wp[f[0]])
    ln = float(np.linalg.norm(nrm))
    if ln < 1e-12:
        return None
    nrm /= ln
    if ptr and ptr.IsValid():
        pc = bbox_cache.ComputeWorldBound(ptr).ComputeCentroid()
        dc = bbox_cache.ComputeWorldBound(disp).ComputeCentroid()
        if float(np.dot(nrm, np.array([pc[0] - dc[0], pc[1] - dc[1], pc[2] - dc[2]]))) < 0:
            nrm = -nrm
    return nrm


def extract(usd_path=DEFAULT_USD, max_gauges=64, with_normals=False):
    stage = Usd.Stage.Open(usd_path)
    if stage is None:
        raise RuntimeError(f"could not open {usd_path}")

    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])

    paths, centers, extents, yaws, normals = [], [], [], [], []
    for i in range(max_gauges):
        gauge_path = f"/World/Meshes/MyGauge{i}"
        if not stage.GetPrimAtPath(gauge_path):
            break
        # The display face is what has to be readable, so use it rather than the
        # whole gauge body.
        display = stage.GetPrimAtPath(gauge_path + "/Gauge/Center/mesh_Display")
        prim = display if (display and display.IsValid()) else stage.GetPrimAtPath(gauge_path)
        bound = bbox_cache.ComputeWorldBound(prim)
        rng = bound.ComputeAlignedRange()
        paths.append(gauge_path)
        centers.append(tuple(bound.ComputeCentroid()))
        extents.append(tuple(rng.GetSize()))
        # Facing direction is read off the gauge root, matching
        # filter_cameras_using_multiple_prims_intersection's own convention.
        yaw = get_prim_world_yaw_deg(stage, gauge_path)
        yaws.append(yaw if yaw is not None else np.nan)
        if with_normals:
            n = display_normal(stage, bbox_cache, gauge_path)
            normals.append(n if n is not None else (np.nan, np.nan, np.nan))

    return (np.array(paths), np.array(centers, dtype=np.float64),
            np.array(extents, dtype=np.float64), np.array(yaws, dtype=np.float64),
            np.array(normals, dtype=np.float64).reshape(-1, 3) if with_normals else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--usd-path", default=DEFAULT_USD)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--display-normals", action="store_true",
                   help="also compute gauge_normals from the dial mesh (needed by "
                        "the hemisphere facing gate)")
    args = p.parse_args()

    paths, centers, extents, yaws, normals = extract(args.usd_path,
                                                     with_normals=args.display_normals)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    arrays = dict(gauge_paths=paths, centers=centers, extents=extents,
                  gauge_yaw_deg=yaws, usd_path=args.usd_path)
    if normals is not None:
        arrays["gauge_normals"] = normals
    np.savez(args.out, **arrays)

    print(f"{len(paths)} gauges from {args.usd_path}")
    print(f"  x {centers[:, 0].min():.2f}..{centers[:, 0].max():.2f}  "
          f"y {centers[:, 1].min():.2f}..{centers[:, 1].max():.2f}  "
          f"z {centers[:, 2].min():.2f}..{centers[:, 2].max():.2f}")
    n_missing_yaw = int(np.isnan(yaws).sum())
    if n_missing_yaw:
        print(f"  WARNING: gauge_yaw_deg undetermined for {n_missing_yaw}/{len(paths)} gauges")
    if normals is not None:
        n_missing_nrm = int((~np.isfinite(normals).all(axis=1)).sum())
        print(f"  gauge_normals resolved for {len(paths) - n_missing_nrm}/{len(paths)} gauges")
        if n_missing_nrm:
            print(f"  WARNING: {n_missing_nrm} gauges have no display normal; the facing "
                  f"gate cannot be applied to them")
        # The generator's convention is (-sin yaw, cos yaw, 0); disagreement here means
        # one of the two is wrong for this scene, and the gate must not be trusted blind.
        t = np.radians(yaws)
        from_yaw = np.stack([-np.sin(t), np.cos(t), np.zeros_like(t)], axis=1)
        ok = np.isfinite(normals).all(axis=1) & np.isfinite(from_yaw).all(axis=1)
        agree = int((np.einsum("ij,ij->i", normals[ok], from_yaw[ok]) > 0.99).sum())
        print(f"  agree with gauge_room.normal_for_yaw(gauge_yaw_deg): {agree}/{int(ok.sum())}")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
