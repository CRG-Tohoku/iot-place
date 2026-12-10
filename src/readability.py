"""Continuous per-(pose, gauge) readability scoring, pure numpy.

This is a *new*, separate layer on top of the existing occlusion-only
visibility pipeline (``gauge_exp_4.py`` / ``iot_selection_data.VisibilityExport``).
It does not read or write any of that pipeline's cache files.

Two signals feed in from elsewhere and are treated as inputs, not recomputed
here:
  * ``fov_visible`` -- derived from candidate pose position/yaw and gauge
    centers via :func:`iot_selection_data.compute_fov_mask` (pure numpy,
    already exists).
  * ``ray_visible`` -- a per-(pose, gauge) occlusion boolean that can only be
    computed inside Isaac Sim (PhysX raycasting). Produced by
    ``gauge_exp_6_readability.py`` and loaded here via
    :class:`RayVisibilityExport`.

Everything else -- distance, viewing angle, projected size, the combined
score, thresholding, and export -- is plain numpy and has no ``pxr``/Isaac
Sim dependency, so it can be written and unit-tested outside Isaac Sim
entirely.

Viewing-angle convention: the task this module implements asks for "the
angle between the gauge normal and the camera viewing direction toward the
gauge." Read literally that's the angle between the (outward) gauge normal
and the camera->gauge direction, which is close to 180 degrees for an ideal
frontal view (the outward normal and camera->gauge point almost opposite
ways) -- backwards from "a frontal view should receive high quality." This
module instead uses the angle between the gauge normal and the gauge->camera
direction, which is 0 degrees for an ideal frontal view and 90 degrees
edge-on -- the only convention consistent with that requirement.
"""

import csv
import json
import math
import os
from dataclasses import dataclass

import numpy as np

import paths  # repository-relative data locations
from iot_selection_data import compute_fov_mask

# Not distributed (not used by the paper's analyses).
DEFAULT_RAY_EXPORT = os.path.join(str(paths.DATA), "readability_ray_export.npz")


@dataclass
class ReadabilityConfig:
    """All thresholds/parameters the scoring formulas use -- nothing hardcoded.

    Attributes:
        fov_y_deg: vertical field of view, degrees. Must match whatever
            frustum the candidate poses/ray export were generated with.
        aspect: horizontal/vertical aspect ratio.
        near, far: frustum near/far planes, world units.
        image_height_px: image height used for the projected-size estimate.
        min_angle_deg: viewing angle at/below which angle_quality is 1.0.
        max_angle_deg: viewing angle at/above which angle_quality is 0.0.
        min_size_px: projected gauge diameter at/below which size_quality is 0.0.
        max_size_px: projected gauge diameter at/above which size_quality is 1.0.
        tau_readability: readability_score threshold for readable_binary.
        top_k: rows kept per gauge in the top-K report.
    """

    fov_y_deg: float = 60.0
    aspect: float = 16.0 / 9.0
    near: float = 0.1
    far: float = 2.0
    image_height_px: int = 480
    min_angle_deg: float = 0.0
    max_angle_deg: float = 60.0
    min_size_px: float = 5.0
    max_size_px: float = 50.0
    tau_readability: float = 0.5
    top_k: int = 10


def gauge_normals_from_yaw(gauge_yaw_deg):
    """``(n_gauges, 3)`` outward facing direction from each gauge's yaw.

    Uses the same horizontal-only ``(sin yaw, cos yaw, 0)`` convention as
    camera forward vectors (``compute_fov_mask``,
    ``compute_camera_rotation_y_axis_degree``) -- gauges are assumed mounted
    with no pitch/roll, matching what the existing pipeline already assumes
    when it compares gauge orientation to camera yaw
    (``prim_frustum.get_prim_euler_rotation`` only ever reads the Z component).
    Entries where ``gauge_yaw_deg`` is NaN produce a NaN normal, which
    downstream functions treat as "unknown" (worst-case quality), not "good."
    """
    yaw = np.asarray(gauge_yaw_deg, dtype=np.float64)
    theta = np.radians(yaw)
    return np.stack([np.sin(theta), np.cos(theta), np.zeros_like(theta)], axis=1)


def gauge_diameter_from_extents(extents):
    """``(n_gauges,)`` diameter estimate from world-axis-aligned bbox extents.

    Gauges are thin discs (``extract_gauge_geometry.py``), so the two
    non-thin extent components are both close to the true diameter regardless
    of which world axis happens to be the thin one -- taking the max is
    robust to gauge orientation without needing to know that axis.
    """
    extents = np.asarray(extents, dtype=np.float64)
    return extents.max(axis=1)


def compute_fov_visibility(positions, yaws, gauge_centers, cfg: ReadabilityConfig):
    """``(n_poses, n_gauges)`` bool -- thin wrapper around ``compute_fov_mask``."""
    return compute_fov_mask(
        positions, yaws, gauge_centers,
        fov_y_deg=cfg.fov_y_deg, aspect=cfg.aspect, near=cfg.near, far=cfg.far,
    )


def _pose_to_gauge_diff(positions, gauge_centers):
    """``(n_poses, n_gauges, 3)`` = camera_position - gauge_center."""
    positions = np.asarray(positions, dtype=np.float64)
    gauge_centers = np.asarray(gauge_centers, dtype=np.float64)
    return positions[:, None, :] - gauge_centers[None, :, :]


def compute_distance(positions, gauge_centers):
    """``(n_poses, n_gauges)`` Euclidean distance from camera to gauge center."""
    diff = _pose_to_gauge_diff(positions, gauge_centers)
    return np.linalg.norm(diff, axis=2)


def compute_view_angle_deg(positions, gauge_centers, gauge_normals):
    """``(n_poses, n_gauges)`` angle in ``[0, 180]`` between gauge normal and
    the gauge->camera direction (0 = camera directly in front of the gauge
    face, 90 = edge-on, >90 = camera behind the gauge's face)."""
    diff = _pose_to_gauge_diff(positions, gauge_centers)  # camera - gauge
    distance = np.linalg.norm(diff, axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        gauge_to_cam = diff / distance[:, :, None]
    normals = np.asarray(gauge_normals, dtype=np.float64)
    cos_angle = np.einsum("ijk,jk->ij", gauge_to_cam, normals)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


def compute_angle_quality(view_angle_deg, min_angle_deg, max_angle_deg):
    """``(n_poses, n_gauges)`` in ``[0, 1]``, 1 at/below ``min_angle_deg``,
    linearly falling to 0 at/above ``max_angle_deg``. NaN angle (unknown
    gauge normal) maps to 0 -- unknown is treated as worst-case, not best."""
    view_angle_deg = np.asarray(view_angle_deg, dtype=np.float64)
    span = max(max_angle_deg - min_angle_deg, 1e-9)
    quality = 1.0 - (view_angle_deg - min_angle_deg) / span
    quality = np.clip(quality, 0.0, 1.0)
    return np.nan_to_num(quality, nan=0.0)


def compute_projected_size_px(distance, gauge_diameter_m, fov_y_deg, image_height_px):
    """``(n_poses, n_gauges)`` analytic pinhole projection of the gauge's real
    diameter onto the image plane -- no live camera prim needed, so this can
    score every candidate pose without rendering it.

    ``pixel_diameter = (diameter_m * image_height_px) / (2 * distance * tan(fov_y/2))``
    """
    distance = np.asarray(distance, dtype=np.float64)
    diameter = np.asarray(gauge_diameter_m, dtype=np.float64)
    tan_y = math.tan(math.radians(fov_y_deg) / 2.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        px = (diameter[None, :] * image_height_px) / (2.0 * distance * tan_y)
    return np.nan_to_num(px, nan=0.0, posinf=0.0, neginf=0.0)


def compute_size_quality(projected_size_px, min_size_px, max_size_px):
    """``(n_poses, n_gauges)`` in ``[0, 1]``, 0 at/below ``min_size_px``,
    linearly rising to 1 at/above ``max_size_px``."""
    projected_size_px = np.asarray(projected_size_px, dtype=np.float64)
    span = max(max_size_px - min_size_px, 1e-9)
    quality = (projected_size_px - min_size_px) / span
    return np.clip(quality, 0.0, 1.0)


def compute_readability_score(fov_visible, ray_visible, size_quality, angle_quality):
    """``(n_poses, n_gauges)`` float in ``[0, 1]``.

    ``R(c, g) = visible_fov * visible_ray * size_quality * angle_quality`` --
    ``fov_visible``/``ray_visible`` are hard 0/1 gates, ``size_quality``/
    ``angle_quality`` are continuous.
    """
    fov = np.asarray(fov_visible, dtype=np.float64)
    ray = np.asarray(ray_visible, dtype=np.float64)
    return fov * ray * np.asarray(size_quality, dtype=np.float64) * np.asarray(angle_quality, dtype=np.float64)


def compute_readable_binary(score, tau_readability):
    """``(n_poses, n_gauges)`` bool: ``score >= tau_readability``."""
    return np.asarray(score) >= tau_readability


def classify_failure_reason(fov_visible, ray_visible, size_quality, angle_quality, readable_binary):
    """``(n_poses, n_gauges)`` object array of short reason strings.

    Priority: readable > outside_fov > occluded > too_small > too_oblique >
    below_threshold. A pair only reaches "below_threshold" when FOV, ray,
    size, and angle are all individually non-zero but their product still
    falls short of ``tau_readability`` -- i.e. no single factor is the
    obvious culprit.
    """
    fov_visible = np.asarray(fov_visible, dtype=bool)
    ray_visible = np.asarray(ray_visible, dtype=bool)
    size_quality = np.asarray(size_quality, dtype=np.float64)
    angle_quality = np.asarray(angle_quality, dtype=np.float64)
    readable_binary = np.asarray(readable_binary, dtype=bool)

    reason = np.full(fov_visible.shape, "below_threshold", dtype=object)
    reason[angle_quality <= 0.0] = "too_oblique"
    reason[size_quality <= 0.0] = "too_small"
    reason[~ray_visible] = "occluded"
    reason[~fov_visible] = "outside_fov"
    reason[readable_binary] = "readable"
    return reason


@dataclass
class RayVisibilityExport:
    """Per-(pose, gauge) occlusion result computed inside Isaac Sim.

    Mirrors ``iot_selection_data.VisibilityExport``'s field convention so the
    two line up positionally, but carries a bool ``ray_visible`` instead of a
    fractional ``V``.
    """

    ray_visible: np.ndarray
    positions: np.ndarray
    yaws: np.ndarray
    gauge_paths: np.ndarray
    pos_ids: np.ndarray
    unique_positions: np.ndarray

    @property
    def n_poses(self):
        return self.ray_visible.shape[0]

    @property
    def n_gauges(self):
        return self.ray_visible.shape[1]


def save_ray_visibility_export(export: RayVisibilityExport, path=DEFAULT_RAY_EXPORT):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path,
        ray_visible=export.ray_visible,
        positions=export.positions,
        yaws=export.yaws,
        gauge_paths=export.gauge_paths,
        pos_ids=export.pos_ids,
        unique_positions=export.unique_positions,
    )
    return path


def load_ray_visibility_export(path=DEFAULT_RAY_EXPORT):
    with np.load(path, allow_pickle=False) as data:
        return RayVisibilityExport(
            ray_visible=data["ray_visible"],
            positions=data["positions"],
            yaws=data["yaws"],
            gauge_paths=data["gauge_paths"],
            pos_ids=data["pos_ids"],
            unique_positions=data["unique_positions"],
        )


@dataclass
class ReadabilityMatrix:
    """Every per-(pose, gauge) signal, all ``(n_poses, n_gauges)`` unless noted."""

    fov_visible: np.ndarray
    ray_visible: np.ndarray
    distance_m: np.ndarray
    view_angle_deg: np.ndarray
    angle_quality: np.ndarray
    projected_size_px: np.ndarray
    size_quality: np.ndarray
    readability_score: np.ndarray
    readable_binary: np.ndarray
    failure_reason: np.ndarray
    positions: np.ndarray
    yaws: np.ndarray
    pos_ids: np.ndarray
    unique_positions: np.ndarray
    gauge_paths: np.ndarray

    @property
    def n_poses(self):
        return self.readability_score.shape[0]

    @property
    def n_gauges(self):
        return self.readability_score.shape[1]


def build_readability_matrix(ray_export: RayVisibilityExport, gauge_centers, gauge_diameter_m,
                              gauge_normals, cfg: ReadabilityConfig) -> ReadabilityMatrix:
    """Combine a :class:`RayVisibilityExport` with gauge geometry into a full
    :class:`ReadabilityMatrix`.

    ``ray_export.positions``/``yaws``/``gauge_paths`` are treated as the
    authoritative pose/gauge ordering; ``gauge_centers``/``gauge_diameter_m``/
    ``gauge_normals`` must already be ordered to match ``ray_export.gauge_paths``
    (this is the caller's responsibility -- see ``readability_report.py``).
    """
    fov_visible = compute_fov_visibility(ray_export.positions, ray_export.yaws, gauge_centers, cfg)
    distance_m = compute_distance(ray_export.positions, gauge_centers)
    view_angle_deg = compute_view_angle_deg(ray_export.positions, gauge_centers, gauge_normals)
    angle_quality = compute_angle_quality(view_angle_deg, cfg.min_angle_deg, cfg.max_angle_deg)
    projected_size_px = compute_projected_size_px(distance_m, gauge_diameter_m, cfg.fov_y_deg, cfg.image_height_px)
    size_quality = compute_size_quality(projected_size_px, cfg.min_size_px, cfg.max_size_px)
    readability_score = compute_readability_score(
        fov_visible, ray_export.ray_visible, size_quality, angle_quality
    )
    readable_binary = compute_readable_binary(readability_score, cfg.tau_readability)
    failure_reason = classify_failure_reason(
        fov_visible, ray_export.ray_visible, size_quality, angle_quality, readable_binary
    )

    return ReadabilityMatrix(
        fov_visible=fov_visible,
        ray_visible=np.asarray(ray_export.ray_visible, dtype=bool),
        distance_m=distance_m,
        view_angle_deg=view_angle_deg,
        angle_quality=angle_quality,
        projected_size_px=projected_size_px,
        size_quality=size_quality,
        readability_score=readability_score,
        readable_binary=readable_binary,
        failure_reason=failure_reason,
        positions=np.asarray(ray_export.positions, dtype=np.float64),
        yaws=np.asarray(ray_export.yaws, dtype=np.float64),
        pos_ids=np.asarray(ray_export.pos_ids, dtype=np.int64),
        unique_positions=np.asarray(ray_export.unique_positions, dtype=np.float64),
        gauge_paths=np.asarray(ray_export.gauge_paths),
    )


def summarize_readability(rm: ReadabilityMatrix, old_export=None, tau_old=0.5):
    """Summary stats dict: readable pairs per candidate/gauge, totals, gauges
    with zero readable candidates, and (if ``old_export`` is given, an
    ``iot_selection_data.VisibilityExport``) an old-vs-new comparison.

    The comparison is per-gauge (reachable at all, from any pose), not a
    pose-level join -- the old and new pipelines generate their own,
    independent candidate pose sets (see the plan's ``orient_diff`` note), so
    a strict row-for-row join isn't well-defined.
    """
    readable = rm.readable_binary
    readable_per_candidate = readable.sum(axis=1)
    readable_per_gauge = readable.sum(axis=0)
    zero_readable_gauges = [
        str(rm.gauge_paths[j]) for j in range(rm.n_gauges) if readable_per_gauge[j] == 0
    ]

    summary = {
        "n_poses": int(rm.n_poses),
        "n_gauges": int(rm.n_gauges),
        "total_readable_pairs": int(readable.sum()),
        "total_pairs": int(readable.size),
        "readable_pairs_per_candidate": {
            int(i): int(v) for i, v in enumerate(readable_per_candidate)
        },
        "readable_candidates_per_gauge": {
            str(rm.gauge_paths[j]): int(readable_per_gauge[j]) for j in range(rm.n_gauges)
        },
        "gauges_with_zero_readable_candidates": zero_readable_gauges,
        "n_gauges_with_zero_readable_candidates": len(zero_readable_gauges),
    }

    if old_export is not None:
        old_reachable = set(
            str(old_export.gauge_paths[j])
            for j in range(len(old_export.gauge_paths))
            if (old_export.V[:, j] >= tau_old).any()
        )
        new_reachable = set(
            str(rm.gauge_paths[j]) for j in range(rm.n_gauges) if readable_per_gauge[j] > 0
        )
        summary["comparison_vs_old_visibility_matrix"] = {
            "old_reachable_gauges": len(old_reachable),
            "new_readable_gauges": len(new_reachable),
            "gauges_newly_unreadable": sorted(old_reachable - new_reachable),
            "gauges_newly_readable": sorted(new_reachable - old_reachable),
        }

    return summary


def top_k_per_gauge(rm: ReadabilityMatrix, k=None):
    """List of dicts, one row per ``(gauge, rank 1..k)``, sorted by
    ``readability_score`` descending."""
    k = rm.n_poses if k is None else k
    rows = []
    for j in range(rm.n_gauges):
        order = np.argsort(-rm.readability_score[:, j], kind="stable")[:k]
        for rank, i in enumerate(order, start=1):
            rows.append(_row(rm, i, j, rank=rank))
    return rows


def _row(rm: ReadabilityMatrix, i, j, rank=None):
    row = {
        "candidate_id": int(i),
        "gauge_id": int(j),
        "gauge_path": str(rm.gauge_paths[j]),
        "candidate_x": float(rm.positions[i, 0]),
        "candidate_y": float(rm.positions[i, 1]),
        "candidate_z": float(rm.positions[i, 2]),
        "candidate_yaw_deg": float(rm.yaws[i]),
        "fov_visible": bool(rm.fov_visible[i, j]),
        "ray_visible": bool(rm.ray_visible[i, j]),
        "distance_m": float(rm.distance_m[i, j]),
        "view_angle_deg": float(rm.view_angle_deg[i, j]),
        "angle_quality": float(rm.angle_quality[i, j]),
        "projected_size_px": float(rm.projected_size_px[i, j]),
        "size_quality": float(rm.size_quality[i, j]),
        "readability_score": float(rm.readability_score[i, j]),
        "readable_binary": bool(rm.readable_binary[i, j]),
        "failure_reason": str(rm.failure_reason[i, j]),
    }
    if rank is not None:
        row["rank"] = rank
    return row


DEBUG_FIELDS = [
    "candidate_id", "gauge_id", "gauge_path",
    "candidate_x", "candidate_y", "candidate_z", "candidate_yaw_deg",
    "fov_visible", "ray_visible", "distance_m", "view_angle_deg", "angle_quality",
    "projected_size_px", "size_quality", "readability_score", "readable_binary", "failure_reason",
]
TOP_K_FIELDS = ["rank"] + DEBUG_FIELDS


def _write_csv(path, fieldnames, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def export_readability_results(rm: ReadabilityMatrix, out_dir, cfg: ReadabilityConfig,
                                 old_export=None, tau_old=0.5, debug_all_pairs=False):
    """Write ``readability_matrix.npz``, ``readability_debug.csv``,
    ``readability_debug.json``, and ``readability_top10_per_gauge.csv`` to
    ``out_dir``; prints the summary. Never touches any ``visibility_*`` file.

    ``readability_debug.csv`` defaults to ``fov_visible == True`` rows only
    -- the full ``n_poses x n_gauges`` cross product can run into the low
    millions of rows; pass ``debug_all_pairs=True`` to dump everything.
    """
    os.makedirs(out_dir, exist_ok=True)

    matrix_path = os.path.join(out_dir, "readability_matrix.npz")
    np.savez_compressed(
        matrix_path,
        fov_visible=rm.fov_visible, ray_visible=rm.ray_visible,
        distance_m=rm.distance_m, view_angle_deg=rm.view_angle_deg,
        angle_quality=rm.angle_quality, projected_size_px=rm.projected_size_px,
        size_quality=rm.size_quality, readability_score=rm.readability_score,
        readable_binary=rm.readable_binary, failure_reason=rm.failure_reason.astype(str),
        positions=rm.positions, yaws=rm.yaws, pos_ids=rm.pos_ids,
        unique_positions=rm.unique_positions, gauge_paths=rm.gauge_paths,
    )

    debug_rows = []
    for i in range(rm.n_poses):
        for j in range(rm.n_gauges):
            if debug_all_pairs or rm.fov_visible[i, j]:
                debug_rows.append(_row(rm, i, j))
    debug_csv_path = os.path.join(out_dir, "readability_debug.csv")
    _write_csv(debug_csv_path, DEBUG_FIELDS, debug_rows)

    top10_rows = top_k_per_gauge(rm, cfg.top_k)
    top10_path = os.path.join(out_dir, "readability_top10_per_gauge.csv")
    _write_csv(top10_path, TOP_K_FIELDS, top10_rows)

    summary = summarize_readability(rm, old_export=old_export, tau_old=tau_old)
    debug_json_path = os.path.join(out_dir, "readability_debug.json")
    with open(debug_json_path, "w") as f:
        json.dump({"config": vars(cfg), "summary": summary}, f, indent=2)

    print(f"readability matrix: {rm.n_poses} poses x {rm.n_gauges} gauges "
          f"({summary['total_readable_pairs']}/{summary['total_pairs']} pairs readable)")
    print(f"  gauges with zero readable candidates: {summary['n_gauges_with_zero_readable_candidates']}")
    if "comparison_vs_old_visibility_matrix" in summary:
        cmp = summary["comparison_vs_old_visibility_matrix"]
        print(f"  vs old visibility matrix: old reachable={cmp['old_reachable_gauges']} "
              f"new readable={cmp['new_readable_gauges']} "
              f"newly_unreadable={len(cmp['gauges_newly_unreadable'])} "
              f"newly_readable={len(cmp['gauges_newly_readable'])}")
    print(f"  {matrix_path}")
    print(f"  {debug_csv_path} ({len(debug_rows)} rows"
          f"{'' if debug_all_pairs else ', fov_visible-only'})")
    print(f"  {top10_path}")
    print(f"  {debug_json_path}")
