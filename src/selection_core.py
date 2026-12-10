"""Pure-numpy IoT device placement selection.

This module deliberately imports nothing from ``util`` (and therefore nothing from
Isaac Sim / USD), so the selection and evaluation stage can run in a plain Python
interpreter once the visibility data has been exported by ``iot_selection_data``.

The candidate set is a list of *poses*: one row per (XYZ position, yaw) pair.  A
selected IoT device occupies a position, so no two selected poses may share the
same position -- that constraint is carried by ``SelectionContext.pos_ids``.

``methods.py`` re-exports everything here so the Isaac-side code keeps working
with ``from methods import *``.
"""

import random
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "SelectionContext",
    "latin_hypercube_sampling",
    "objective_components",
    "objective",
    "repair_distinct_positions",
    "select_greedy_composite",
    "solve_set_cover_greedy",
    "select_top_coverage",
    "select_random",
    "lh_rpso",
    "hybrid_metaheuristic",
    "evaluate_selection",
    "per_gauge_table",
    "SELECTORS",
]


@dataclass
class SelectionContext:
    """Everything a selector needs beyond the visibility matrix itself.

    Attributes:
        pos_ids: ``(n_poses,)`` group id per pose; poses sharing an id sit at the
            same XYZ point and are therefore mutually exclusive.
        positions: ``(n_poses, 3)`` world XYZ of each pose.
        tau: a gauge counts as readable from a pose when its visible fraction is
            ``>= tau``.
        n_opt: redundancy saturates once a gauge is seen by ``n_opt`` devices.
        weights: ``(w_coverage, w_quality, w_redundancy)`` for the composite J.
        min_distance: optional extra Euclidean separation between devices, in
            scene units.  ``0.0`` disables it (distinct positions still apply).
        rng: source of randomness for the stochastic selectors.
    """

    pos_ids: np.ndarray
    positions: np.ndarray
    tau: float = 0.5
    n_opt: int = 2
    weights: tuple = (0.5, 0.3, 0.2)
    min_distance: float = 0.0
    rng: np.random.Generator = field(default=None)

    def __post_init__(self):
        self.pos_ids = np.asarray(self.pos_ids, dtype=np.int64)
        self.positions = np.asarray(self.positions, dtype=np.float64)
        if self.rng is None:
            self.rng = np.random.default_rng(0)


# -----------------------------------------------------------------------------
# Objective
# -----------------------------------------------------------------------------

def objective_components(indices, visibility_matrix, ctx):
    """Return ``(c_vis, q_vis, r_red)`` for a set of pose indices.

    ``c_vis``  fraction of gauges readable (best visible fraction >= tau).
    ``q_vis``  mean over gauges of the best visible fraction achieved.
    ``r_red``  mean over gauges of ``min(#readable views, n_opt) / n_opt``.

    Works unchanged on a binary 0/1 matrix (with the default ``tau=0.5``) as well
    as on the fractional quality matrix.
    """
    V = np.asarray(visibility_matrix)
    num_targets = V.shape[1]
    indices = [int(i) for i in indices]
    if not indices:
        return 0.0, 0.0, 0.0

    sub = V[indices]
    best = sub.max(axis=0)
    counts = (sub >= ctx.tau).sum(axis=0)

    c_vis = float((best >= ctx.tau).sum()) / num_targets
    q_vis = float(best.sum()) / num_targets
    r_red = float(np.minimum(counts, ctx.n_opt).sum()) / (num_targets * ctx.n_opt)
    return c_vis, q_vis, r_red


def objective(indices, visibility_matrix, ctx):
    """Composite score ``J = w1*c_vis + w2*q_vis + w3*r_red``.

    There is no device-count penalty: every selector is asked for exactly ``K``
    devices, so the cost term of the original formulation is constant.
    """
    w1, w2, w3 = ctx.weights
    c_vis, q_vis, r_red = objective_components(indices, visibility_matrix, ctx)
    return w1 * c_vis + w2 * q_vis + w3 * r_red


def _marginal_scores(V, ctx, best, counts):
    """Vectorised J for adding each candidate pose to the current state.

    ``best``/``counts`` describe the already-selected devices.  Returns a
    ``(n_poses,)`` array of the J value that each pose would produce.
    """
    w1, w2, w3 = ctx.weights
    num_targets = V.shape[1]

    new_best = np.maximum(V, best)
    new_counts = counts + (V >= ctx.tau)

    c_vis = (new_best >= ctx.tau).sum(axis=1) / num_targets
    q_vis = new_best.sum(axis=1) / num_targets
    r_red = np.minimum(new_counts, ctx.n_opt).sum(axis=1) / (num_targets * ctx.n_opt)
    return w1 * c_vis + w2 * q_vis + w3 * r_red


class _PositionBlocker:
    """Tracks which poses are still selectable under the position constraints."""

    def __init__(self, ctx, n_poses):
        self.ctx = ctx
        self.available = np.ones(n_poses, dtype=bool)

    def take(self, idx):
        """Mark ``idx`` as used and block every pose it excludes."""
        ctx = self.ctx
        self.available &= ctx.pos_ids != ctx.pos_ids[idx]
        if ctx.min_distance > 0.0:
            d = np.linalg.norm(ctx.positions - ctx.positions[idx], axis=1)
            self.available &= d >= ctx.min_distance

    def any_left(self):
        return bool(self.available.any())


# -----------------------------------------------------------------------------
# Selectors -- all share the signature ``f(visibility_matrix, K, ctx) -> [int]``
# -----------------------------------------------------------------------------

def select_greedy_composite(visibility_matrix, max_cameras, ctx):
    """Greedy maximisation of the composite objective J.

    Primary method: at each round pick the pose with the largest marginal J,
    skipping positions already taken.  Stops early only if J can no longer be
    improved or no position remains.
    """
    V = np.asarray(visibility_matrix, dtype=np.float32)
    n_poses, num_targets = V.shape

    blocker = _PositionBlocker(ctx, n_poses)
    best = np.zeros(num_targets, dtype=np.float32)
    counts = np.zeros(num_targets, dtype=np.int32)
    current = 0.0
    selected = []

    while len(selected) < max_cameras and blocker.any_left():
        scores = _marginal_scores(V, ctx, best, counts)
        scores[~blocker.available] = -np.inf
        pick = int(np.argmax(scores))
        if scores[pick] <= current + 1e-12:
            break
        selected.append(pick)
        current = float(scores[pick])
        best = np.maximum(best, V[pick])
        counts = counts + (V[pick] >= ctx.tau)
        blocker.take(pick)

    return selected


def solve_set_cover_greedy(visibility_matrix, max_cameras, ctx):
    """Greedy approximation of the set cover problem.

    Binary baseline: a gauge is either covered (some device reads it at
    ``>= tau``) or not.  Saturates as soon as every reachable gauge is covered,
    which is exactly what makes it a useful contrast to the composite greedy.
    """
    V = np.asarray(visibility_matrix)
    B = V >= ctx.tau
    n_poses, num_targets = B.shape

    blocker = _PositionBlocker(ctx, n_poses)
    uncovered = np.ones(num_targets, dtype=bool)
    selected = []

    while len(selected) < max_cameras and uncovered.any() and blocker.any_left():
        gains = (B & uncovered).sum(axis=1).astype(np.int64)
        gains[~blocker.available] = -1
        pick = int(np.argmax(gains))
        if gains[pick] <= 0:
            break
        selected.append(pick)
        uncovered &= ~B[pick]
        blocker.take(pick)

    return selected


def select_top_coverage(visibility_matrix, max_cameras, ctx):
    """Select poses by raw coverage size, skipping ones that add nothing new."""
    V = np.asarray(visibility_matrix)
    B = V >= ctx.tau
    n_poses, num_targets = B.shape

    order = np.argsort(-B.sum(axis=1), kind="stable")
    blocker = _PositionBlocker(ctx, n_poses)
    covered = np.zeros(num_targets, dtype=bool)
    selected = []

    for idx in order:
        if len(selected) >= max_cameras:
            break
        idx = int(idx)
        if not blocker.available[idx]:
            continue
        if not (B[idx] & ~covered).any():
            continue
        selected.append(idx)
        covered |= B[idx]
        blocker.take(idx)

    return selected


def select_random(visibility_matrix, max_cameras, ctx):
    """Uniformly random poses under the position constraint (baseline floor).

    Sampling is over *all* poses, including the many with no visible gauge, so
    this is an honest lower bound rather than a random pick among good poses.
    """
    V = np.asarray(visibility_matrix)
    n_poses = V.shape[0]

    blocker = _PositionBlocker(ctx, n_poses)
    selected = []
    while len(selected) < max_cameras and blocker.any_left():
        pool = np.flatnonzero(blocker.available)
        pick = int(ctx.rng.choice(pool))
        selected.append(pick)
        blocker.take(pick)
    return selected


# -----------------------------------------------------------------------------
# Metaheuristics
# -----------------------------------------------------------------------------

def latin_hypercube_sampling(bounds, samples, rng=None):
    """Generate Latin Hypercube samples within ``bounds``."""
    rng = rng if rng is not None else np.random.default_rng()
    dims = len(bounds)
    result = np.empty((samples, dims), dtype=float)
    for i, (low, high) in enumerate(bounds):
        perm = rng.permutation(samples)
        result[:, i] = low + (perm + rng.random(samples)) / samples * (high - low)
    return result


def repair_distinct_positions(indices, visibility_matrix, ctx):
    """Make a particle feasible: one device per position.

    Free integer sampling in PSO happily puts several particles' devices on the
    same XYZ point.  Keep the first occurrence of each position and refill the
    collisions with the highest marginal-J pose still available.
    """
    V = np.asarray(visibility_matrix, dtype=np.float32)
    n_poses, num_targets = V.shape
    k = len(indices)

    blocker = _PositionBlocker(ctx, n_poses)
    best = np.zeros(num_targets, dtype=np.float32)
    counts = np.zeros(num_targets, dtype=np.int32)
    kept = []

    for raw in indices:
        idx = int(np.clip(int(raw), 0, n_poses - 1))
        if blocker.available[idx]:
            kept.append(idx)
            best = np.maximum(best, V[idx])
            counts = counts + (V[idx] >= ctx.tau)
            blocker.take(idx)

    while len(kept) < k and blocker.any_left():
        scores = _marginal_scores(V, ctx, best, counts)
        scores[~blocker.available] = -np.inf
        pick = int(np.argmax(scores))
        kept.append(pick)
        best = np.maximum(best, V[pick])
        counts = counts + (V[pick] >= ctx.tau)
        blocker.take(pick)

    return kept


def lh_rpso(visibility_matrix, max_cameras, ctx,
            iterations=50, swarm_size=20, w=0.5, c1=1.5, c2=1.5):
    """Latin Hypercube resampling PSO over pose indices."""
    V = np.asarray(visibility_matrix, dtype=np.float32)
    num_candidates = V.shape[0]
    rng = ctx.rng

    bounds = [(0, num_candidates - 1)] * max_cameras
    swarm_pos = np.round(latin_hypercube_sampling(bounds, swarm_size, rng)).astype(int)
    swarm_vel = np.zeros_like(swarm_pos, dtype=float)

    repaired = [repair_distinct_positions(p, V, ctx) for p in swarm_pos]
    p_best = [list(r) for r in repaired]
    p_best_val = np.array([objective(r, V, ctx) for r in repaired])

    g_best_idx = int(np.argmax(p_best_val))
    g_best = list(p_best[g_best_idx])
    g_best_val = float(p_best_val[g_best_idx])

    for _ in range(iterations):
        for i in range(swarm_size):
            r1, r2 = rng.random(2)
            pb = np.array(_pad(p_best[i], max_cameras, num_candidates))
            gb = np.array(_pad(g_best, max_cameras, num_candidates))
            swarm_vel[i] = (
                w * swarm_vel[i]
                + c1 * r1 * (pb - swarm_pos[i])
                + c2 * r2 * (gb - swarm_pos[i])
            )
            swarm_pos[i] = np.clip(
                np.round(swarm_pos[i] + swarm_vel[i]).astype(int), 0, num_candidates - 1
            )

            cand = repair_distinct_positions(swarm_pos[i], V, ctx)
            val = objective(cand, V, ctx)
            if val > p_best_val[i]:
                p_best[i] = list(cand)
                p_best_val[i] = val
                if val > g_best_val:
                    g_best = list(cand)
                    g_best_val = val

    return [int(p) for p in g_best]


def _pad(indices, k, num_candidates):
    """Pad/trim an index list to length ``k`` so it can drive PSO arithmetic."""
    out = list(indices)[:k]
    while len(out) < k:
        out.append(out[-1] if out else 0)
    return out


def _vns_local_search(particle, visibility_matrix, ctx, neighborhoods=3):
    """Variable Neighborhood Search refinement of one particle."""
    V = np.asarray(visibility_matrix, dtype=np.float32)
    num_candidates = V.shape[0]
    rng = ctx.rng

    best = list(particle)
    best_val = objective(best, V, ctx)

    for k in range(1, neighborhoods + 1):
        candidate = list(best)
        if not candidate:
            break
        for _ in range(k):
            pos = int(rng.integers(0, len(candidate)))
            candidate[pos] = int(rng.integers(0, num_candidates))
        candidate = repair_distinct_positions(candidate, V, ctx)
        val = objective(candidate, V, ctx)
        if val > best_val:
            best, best_val = candidate, val

    return best, best_val


def hybrid_metaheuristic(visibility_matrix, max_cameras, ctx,
                         iterations=50, swarm_size=20, w=0.5, c1=1.5, c2=1.5,
                         top_frac=0.2, neighborhoods=3):
    """LH-RPSO with Variable Neighborhood Search on the best particles."""
    V = np.asarray(visibility_matrix, dtype=np.float32)
    num_candidates = V.shape[0]
    rng = ctx.rng

    bounds = [(0, num_candidates - 1)] * max_cameras
    swarm_pos = np.round(latin_hypercube_sampling(bounds, swarm_size, rng)).astype(int)
    swarm_vel = np.zeros_like(swarm_pos, dtype=float)

    repaired = [repair_distinct_positions(p, V, ctx) for p in swarm_pos]
    p_best = [list(r) for r in repaired]
    p_best_val = np.array([objective(r, V, ctx) for r in repaired])

    g_best_idx = int(np.argmax(p_best_val))
    g_best = list(p_best[g_best_idx])
    g_best_val = float(p_best_val[g_best_idx])

    for _ in range(iterations):
        for i in range(swarm_size):
            r1, r2 = rng.random(2)
            pb = np.array(_pad(p_best[i], max_cameras, num_candidates))
            gb = np.array(_pad(g_best, max_cameras, num_candidates))
            swarm_vel[i] = (
                w * swarm_vel[i]
                + c1 * r1 * (pb - swarm_pos[i])
                + c2 * r2 * (gb - swarm_pos[i])
            )
            swarm_pos[i] = np.clip(
                np.round(swarm_pos[i] + swarm_vel[i]).astype(int), 0, num_candidates - 1
            )

            cand = repair_distinct_positions(swarm_pos[i], V, ctx)
            val = objective(cand, V, ctx)
            if val > p_best_val[i]:
                p_best[i] = list(cand)
                p_best_val[i] = val
                if val > g_best_val:
                    g_best = list(cand)
                    g_best_val = val

        num_top = max(1, int(top_frac * swarm_size))
        for idx in np.argsort(-p_best_val)[:num_top]:
            improved, val = _vns_local_search(p_best[idx], V, ctx, neighborhoods)
            if val > p_best_val[idx]:
                p_best[idx] = list(improved)
                p_best_val[idx] = val
                if val > g_best_val:
                    g_best = list(improved)
                    g_best_val = val

    return [int(p) for p in g_best]


#: Name -> (selector, is_stochastic).  Drives the comparison run.
SELECTORS = {
    "GreedyComposite": (select_greedy_composite, False),
    "SetCoverGreedy": (solve_set_cover_greedy, False),
    "TopCoverage": (select_top_coverage, False),
    "LH-RPSO": (lh_rpso, True),
    "HybridMH": (hybrid_metaheuristic, True),
    "Random": (select_random, True),
}


# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------

def evaluate_selection(visibility_matrix, indices, gauge_paths, ctx):
    """Metrics for one selected device set.

    Reachability is measured against the *full* candidate set, so a gauge that no
    pose in the scene can see is reported as a scene limitation instead of
    silently dragging down every algorithm's coverage score.
    """
    V = np.asarray(visibility_matrix, dtype=np.float32)
    num_targets = V.shape[1]
    indices = [int(i) for i in indices]

    reachable = (V >= ctx.tau).any(axis=0)
    n_reachable = int(reachable.sum())

    if indices:
        sub = V[indices]
        best = sub.max(axis=0)
        counts = (sub >= ctx.tau).sum(axis=0)
    else:
        best = np.zeros(num_targets, dtype=np.float32)
        counts = np.zeros(num_targets, dtype=np.int64)

    c_vis, q_vis, r_red = objective_components(indices, V, ctx)
    readable = best >= ctx.tau

    return {
        "n_devices": len(indices),
        "coverage_rate_pct": 100.0 * c_vis,
        "coverage_reachable_pct": 100.0 * int(readable.sum()) / n_reachable if n_reachable else 0.0,
        "coverage_any_pct": 100.0 * float((best > 0).sum()) / num_targets,
        "gauges_readable": int(readable.sum()),
        "gauges_total": num_targets,
        "gauges_reachable": n_reachable,
        "mean_quality": float(best.mean()),
        "sum_quality": float(best.sum()),
        "redundancy_index": float(counts[reachable].mean()) if n_reachable else 0.0,
        "redundancy_score": r_red,
        "min_gauge_quality": float(best[reachable].min()) if n_reachable else 0.0,
        "objective_J": objective(indices, V, ctx),
        "unreachable_gauges": [gauge_paths[j] for j in np.flatnonzero(~reachable)],
    }


def per_gauge_table(visibility_matrix, indices, gauge_paths, ctx):
    """Per-gauge breakdown of who sees what, for the coverage report."""
    V = np.asarray(visibility_matrix, dtype=np.float32)
    indices = [int(i) for i in indices]
    reachable = (V >= ctx.tau).any(axis=0)

    rows = []
    for j, path in enumerate(gauge_paths):
        col = V[indices, j] if indices else np.zeros(0, dtype=np.float32)
        if col.size and col.max() > 0:
            rank = int(np.argmax(col))
            best_vis = float(col[rank])
        else:
            # No selected device sees this gauge at all -- argmax would otherwise
            # point at device 0 and read as if it did.
            rank, best_vis = -1, 0.0
        rows.append({
            "gauge": path,
            "reachable": bool(reachable[j]),
            "best_visibility": best_vis,
            "readable": bool(best_vis >= ctx.tau),
            "n_views_above_tau": int((col >= ctx.tau).sum()),
            "best_device_rank": rank,
            "best_device_pose_index": indices[rank] if rank >= 0 else -1,
        })
    return rows
