"""Export the Isaac Sim visibility results into plain numpy arrays.

``gauge_exp_4.py`` caches its raycast results as a pickle of dicts whose camera
positions are ``pxr.Gf.Vec3d``.  That is the only Isaac Sim dependency in the
file, so shimming ``pxr.Gf`` is enough to read it from an ordinary interpreter.

The export is written once to an ``.npz`` next to the pickle; after that the
selection run never touches the 56 MB pickle again.
"""

import math
import os
import pickle
import re
import sys
import types
from dataclasses import dataclass

import numpy as np

import paths  # repository-relative data locations

CACHE_DIR = str(paths.DATA)
# The raw Isaac Sim pickle is not distributed; only its exported .npz is.
DEFAULT_PKL = os.path.join(CACHE_DIR, "visibility_results_filtered.pkl")
DEFAULT_EXPORT = str(paths.CS_V1)

_GAUGE_NUM = re.compile(r"MyGauge(\d+)")


def install_pxr_shim():
    """Make ``pxr.Gf.Vec3d`` unpicklable without Isaac Sim.

    No-op when the real ``pxr`` is importable (i.e. when running inside Kit).
    """
    try:
        import pxr  # noqa: F401
        from pxr import Gf  # noqa: F401
        return False
    except ImportError:
        pass

    class Vec3d(tuple):
        """Minimal stand-in: a 3-tuple that pickles back to itself."""

        def __new__(cls, *args):
            if len(args) == 1 and hasattr(args[0], "__iter__"):
                args = tuple(args[0])
            return super().__new__(cls, tuple(float(x) for x in args))

        def __reduce__(self):
            return (Vec3d, tuple(self))

    gf = types.ModuleType("pxr.Gf")
    gf.Vec3d = Vec3d
    gf.Vec3f = Vec3d
    pxr = types.ModuleType("pxr")
    pxr.Gf = gf
    sys.modules.setdefault("pxr", pxr)
    sys.modules.setdefault("pxr.Gf", gf)
    return True


@dataclass
class VisibilityExport:
    """Candidate poses and their per-gauge visibility, as plain numpy.

    Attributes:
        V: ``(n_poses, n_gauges) float32`` fraction of each gauge's sample points
            visible from the pose.
        positions: ``(n_poses, 3) float64`` world XYZ of each pose.
        yaws: ``(n_poses,) float64`` yaw in degrees.
        gauge_paths: ``(n_gauges,)`` prim paths, ordered by MyGauge index.
        pos_ids: ``(n_poses,) int64`` group id -- poses sharing an id sit at the
            same XYZ point.
        unique_positions: ``(n_positions, 3) float64`` the distinct XYZ points.
    """

    V: np.ndarray
    positions: np.ndarray
    yaws: np.ndarray
    gauge_paths: np.ndarray
    pos_ids: np.ndarray
    unique_positions: np.ndarray
    mask: np.ndarray = None

    def yaw_dependent(self):
        """True when the source data already varies with camera orientation.

        Before the FOV fix in ``is_gauge_readable_ray``, all 18 yaws sampled at a
        candidate point produced byte-identical visibility rows.  If that is
        still the case, the export came from the old pipeline and needs an
        external field-of-view gate; if rows differ, the raycast already applied
        one and gating again would double-count.
        """
        order = np.argsort(self.pos_ids, kind="stable")
        pid, rows = self.pos_ids[order], self.V[order]
        starts = np.flatnonzero(np.r_[True, pid[1:] != pid[:-1]])
        ends = np.r_[starts[1:], len(pid)]
        for s, t in zip(starts, ends):
            if t - s > 1 and not np.allclose(rows[s:t], rows[s]):
                return True
        return False

    def effective_V(self, fov_gated=True, gauge_centers=None, **fov_kw):
        """Visibility actually usable by a fixed camera.

        ``V`` alone is occlusion-only: ``is_gauge_readable_ray`` (util.py:1542)
        computes ``camera_forward`` and never uses it, so a gauge *behind* the
        camera scores as fully visible and all 18 yaws at a position get an
        identical row.  Gating by the field of view is what makes a device's
        orientation mean anything.

        Two gates are available:
          * ``gauge_centers`` given -> the frustum is recomputed from geometry
            (preferred; see :func:`compute_fov_mask`).
          * otherwise -> the ``mask`` recorded by
            ``filter_cameras_using_multiple_prims_intersection``.  That mask is
            built from ``compute_camera_rotation_y_axis_degree``, whose
            quaternion components are assembled in the wrong order
            (``Quatd(x, (y, z, w))`` instead of ``Quatd(w, (x, y, z))``), so it
            is kept only as a fallback.
        """
        if not fov_gated:
            return self.V
        if gauge_centers is not None:
            mask = compute_fov_mask(self.positions, self.yaws, gauge_centers, **fov_kw)
            return self.V * mask
        if self.mask is None:
            raise ValueError("export has no frustum mask; rebuild it with --rebuild")
        return self.V * self.mask

    @property
    def n_poses(self):
        return self.V.shape[0]

    @property
    def n_gauges(self):
        return self.V.shape[1]

    def summary(self):
        reachable = int((self.V > 0).any(axis=0).sum())
        # The legacy pipeline mask is only meaningful for pre-fix exports; once
        # the raycast applies its own frustum test the mask is stale.
        fov = ""
        if self.mask is not None and not self.yaw_dependent():
            fov = f" fov_reachable={int((self.effective_V() > 0).any(axis=0).sum())}"
        return (
            f"poses={self.n_poses} positions={len(self.unique_positions)} "
            f"gauges={self.n_gauges} reachable={reachable}{fov} "
            f"V={self.V.shape}{self.V.dtype}"
        )


DEFAULT_GEOMETRY = os.path.join(str(paths.GEOMETRY_DIR), "gauge_geometry.npz")


def load_gauge_centers(path=DEFAULT_GEOMETRY):
    """Gauge display centres written by ``extract_gauge_geometry.py``."""
    if not os.path.exists(path):
        return None
    with np.load(path, allow_pickle=False) as data:
        return data["centers"]


def load_gauge_geometry_full(path=DEFAULT_GEOMETRY):
    """``centers``/``extents``/``gauge_yaw_deg`` written by ``extract_gauge_geometry.py``.

    Separate from :func:`load_gauge_centers` so that function's centers-only
    contract stays untouched for existing callers. Returns ``None`` if the
    cache doesn't exist; ``gauge_yaw_deg`` is ``None`` if the cache predates
    that field.
    """
    if not os.path.exists(path):
        return None
    with np.load(path, allow_pickle=False) as data:
        return {
            "gauge_paths": data["gauge_paths"] if "gauge_paths" in data else None,
            "centers": data["centers"],
            "extents": data["extents"] if "extents" in data else None,
            "gauge_yaw_deg": data["gauge_yaw_deg"] if "gauge_yaw_deg" in data else None,
        }


def compute_fov_mask(positions, yaws, gauge_centers,
                     fov_y_deg=60.0, aspect=16.0 / 9.0, near=0.1, far=2.0):
    """``(n_poses, n_gauges)`` bool: is each gauge inside the camera frustum?

    Uses the same frustum as ``gauge_exp_4.py`` (60 deg vertical, 16:9, 0.1-2.0 m).

    The yaw convention -- forward ``(sin, cos, 0)`` with world ``+Z`` up -- was
    recovered empirically rather than taken from
    ``compute_camera_rotation_y_axis_degree``, whose quaternion is mis-assembled.
    Of the poses that survived the pipeline's own camera filter, 99.9% have at
    least one gauge in frame under this convention, against 70-74% for every
    other axis/sign combination.
    """
    positions = np.asarray(positions, dtype=np.float64)
    centers = np.asarray(gauge_centers, dtype=np.float64)
    theta = np.radians(np.asarray(yaws, dtype=np.float64))

    forward = np.stack([np.sin(theta), np.cos(theta), np.zeros_like(theta)], axis=1)
    up_world = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, up_world)
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    up = np.cross(right, forward)

    tan_y = math.tan(math.radians(fov_y_deg) / 2.0)
    tan_x = tan_y * aspect

    mask = np.zeros((len(positions), len(centers)), dtype=bool)
    for j, center in enumerate(centers):
        v = center - positions
        z = (v * forward).sum(axis=1)
        x = (v * right).sum(axis=1)
        y = (v * up).sum(axis=1)
        mask[:, j] = (z >= near) & (z <= far) & (np.abs(x) <= z * tan_x) & (np.abs(y) <= z * tan_y)
    return mask


def _gauge_sort_key(path):
    m = _GAUGE_NUM.search(str(path))
    return (0, int(m.group(1))) if m else (1, str(path))


def build_export_from_pickle(pkl_path=DEFAULT_PKL):
    """Read the visibility pickle and turn it into a :class:`VisibilityExport`."""
    install_pxr_shim()
    with open(pkl_path, "rb") as f:
        results = pickle.load(f)

    if not results:
        raise ValueError(f"{pkl_path} contains no visibility results")

    gauge_paths = sorted(
        {str(p) for p, _ in results[0]["visible_targets_prob"]}, key=_gauge_sort_key
    )
    gauge_index = {g: i for i, g in enumerate(gauge_paths)}

    n, g = len(results), len(gauge_paths)
    V = np.zeros((n, g), dtype=np.float32)
    mask = np.zeros((n, g), dtype=bool)
    positions = np.zeros((n, 3), dtype=np.float64)
    yaws = np.zeros(n, dtype=np.float64)

    for row, entry in enumerate(results):
        for path, frac in entry["visible_targets_prob"]:
            j = gauge_index.get(str(path))
            if j is not None:
                V[row, j] = frac
        cam = entry["camera"]
        # Per-gauge frustum test recorded by the camera filtering stage.
        if cam.get("mask") is not None:
            mask[row] = np.asarray(cam["mask"], dtype=bool)
        positions[row] = tuple(cam["position"])
        # get_candidate_cameras_around stores euler as [roll, yaw, pitch]; the
        # 20-degree sweep lives in element 1.
        yaws[row] = float(cam["euler"][1])

    unique_positions, pos_ids = np.unique(positions, axis=0, return_inverse=True)

    return VisibilityExport(
        V=V,
        positions=positions,
        yaws=yaws,
        gauge_paths=np.array(gauge_paths),
        pos_ids=pos_ids.astype(np.int64),
        unique_positions=unique_positions,
        mask=mask,
    )


def save_export(export, cache_path=DEFAULT_EXPORT):
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(
        cache_path,
        V=export.V,
        positions=export.positions,
        yaws=export.yaws,
        gauge_paths=export.gauge_paths,
        pos_ids=export.pos_ids,
        unique_positions=export.unique_positions,
        mask=export.mask,
    )
    return cache_path


def load_visibility_export(pkl_path=DEFAULT_PKL, cache_path=DEFAULT_EXPORT, rebuild=False):
    """Load the numpy export, building it from the pickle on first use."""
    if not rebuild and os.path.exists(cache_path):
        with np.load(cache_path, allow_pickle=False) as data:
            return VisibilityExport(
                V=data["V"],
                positions=data["positions"],
                yaws=data["yaws"],
                gauge_paths=data["gauge_paths"],
                pos_ids=data["pos_ids"],
                unique_positions=data["unique_positions"],
                mask=data["mask"] if "mask" in data else None,
            )

    export = build_export_from_pickle(pkl_path)
    save_export(export, cache_path)
    return export


if __name__ == "__main__":
    exp = load_visibility_export(rebuild="--rebuild" in sys.argv)
    print(exp.summary())
