"""Preregistered equal-budget placement methods (docs/PREREGISTRATION.md §4).

Every method returns exactly K candidate indices at K distinct positions
(``_PositionBlocker``), except B0 whose original stop-at-saturation rule is the
point of including it.  All methods see only the SELECTION scenario tensor;
none sees evaluation scenarios.

Method ids
  B0  NominalGreedy        coverage-first, stops at nominal saturation
  B1  CoverageRedundancy   B0, then lexicographic redundancy completion to K
  B2  GreedyComposite      0.5 cov + 0.3 quality + 0.2 redundancy(n_opt=2), filled to K
  B3  ExpectedGreedy       max thresholded expected coverage over S_sel
  B4  RiskAwareGreedy      max E_thr - lambda * CVaR_frac (lambda = 1)
  B5  ReliabilityGreedy    published surrogate: E_soft + Service - 0.25 * CVaR_gauges
  B5n ReliabilityGreedyNorm same, CVaR normalised by |critical| (w_risk = 1/|crit|)
  B6  RobustMaxMin         max worst-scenario thresholded coverage, tie E_thr
  RND RandomFeasible       uniform over feasible candidates
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import rev_common as rc  # noqa: E402

from reliability_selection import (ReliabilityContext, select_nominal_greedy,  # noqa: E402
                                   select_reliability_greedy)
from selection_core import _PositionBlocker  # noqa: E402

METHODS = ["B0", "B1", "B2", "B3", "B4", "B5", "B5n", "B6", "RND"]
METHOD_NAMES = {
    "B0": "NominalGreedy", "B1": "CoverageRedundancy", "B2": "GreedyComposite",
    "B3": "ExpectedGreedy", "B4": "RiskAwareGreedy", "B5": "ReliabilityGreedy",
    "B5n": "ReliabilityGreedyNorm", "B6": "RobustMaxMin", "RND": "RandomFeasible",
}
LAMBDA_B4 = 1.0
TARGET = 0.5
# Minimum separation (m) between selected camera positions. 0.0 = preregistered
# exact-coordinate distinctness. Set via set_min_distance() for the ORC-D4 arm.
MIN_DISTANCE = 0.0


def set_min_distance(d):
    global MIN_DISTANCE
    MIN_DISTANCE = float(d)


def make_ctx(scene, P_sel, w_risk=0.25, w_n1=1.0, seed=0):
    weights = np.array([c.weight for c in scene.crit], dtype=np.float64)
    targets = np.array([c.min_read_probability for c in scene.crit], dtype=np.float64)
    return ReliabilityContext(
        min_distance=MIN_DISTANCE,
        pos_ids=scene.pos_ids, positions=scene.positions, tau=rc.TAU,
        rng=np.random.default_rng(seed), P_scenarios=np.asarray(P_sel, dtype=np.float64),
        critical_indices=tuple(int(g) for g in scene.crit_idx),
        weights_per_gauge=weights, targets_per_gauge=targets,
        costs=np.zeros(scene.n_cand), w_expected=1.0, w_service=1.0, w_n1=w_n1,
        w_risk=w_risk, cvar_alpha=rc.CVAR_ALPHA, rho=0.0, p_source="visibility_proxy")


class _Ctx:
    """Minimal ctx for _PositionBlocker."""

    def __init__(self, scene):
        self.pos_ids = scene.pos_ids
        self.positions = scene.positions
        self.min_distance = MIN_DISTANCE


# ---------------------------------------------------------------------------

def _coverage_redundancy(scene, k, start):
    V = scene.V[:, scene.crit_idx]
    B = V >= rc.TAU
    blocker = _PositionBlocker(_Ctx(scene), scene.n_cand)
    sel = []
    for i in start:
        sel.append(int(i))
        blocker.take(int(i))
    r = B[sel].sum(axis=0) if sel else np.zeros(V.shape[1], dtype=np.int64)
    best = V[sel].max(axis=0) if sel else np.zeros(V.shape[1])
    while len(sel) < k and blocker.any_left():
        avail = np.flatnonzero(blocker.available)
        Ba = B[avail]
        # lexicographic gains: level j counts gauges currently at r == j-1 that
        # the candidate covers; then quality tie-break.
        levels = [(Ba & (r == j)[None, :]).sum(axis=1) for j in range(0, k + 1)]
        qual = np.maximum(best[None, :], V[avail]).sum(axis=1)
        keys = tuple([qual] + levels[::-1])        # np.lexsort: last key primary
        order = np.lexsort(keys)
        pick = int(avail[order[-1]])
        sel.append(pick)
        r = r + B[pick]
        best = np.maximum(best, V[pick])
        blocker.take(pick)
    return sel


def _greedy_composite_fill(scene, k, w=(0.5, 0.3, 0.2), n_opt=2):
    V = scene.V[:, scene.crit_idx].astype(np.float64)
    G = V.shape[1]
    blocker = _PositionBlocker(_Ctx(scene), scene.n_cand)
    best = np.zeros(G)
    counts = np.zeros(G)
    sel = []
    while len(sel) < k and blocker.any_left():
        nb = np.maximum(best[None, :], V)
        nc = counts[None, :] + (V >= rc.TAU)
        score = (w[0] * (nb >= rc.TAU).sum(1) / G + w[1] * nb.sum(1) / G
                 + w[2] * np.minimum(nc, n_opt).sum(1) / (G * n_opt))
        score[~blocker.available] = -np.inf
        pick = int(np.argmax(score))
        sel.append(pick)
        best = nb[pick]
        counts = nc[pick]
        blocker.take(pick)
    return sel


def _scenario_greedy(scene, P_sel, k, mode, lam=LAMBDA_B4, chunk=512):
    """Greedy on thresholded scenario metrics (B3 expected, B4 risk, B6 max-min)."""
    P = P_sel[:, :, scene.crit_idx].astype(np.float32)
    S, C, G = P.shape
    q = max(1, int(math.ceil(rc.CVAR_ALPHA * S)))
    blocker = _PositionBlocker(_Ctx(scene), C)
    miss = np.ones((S, G), dtype=np.float32)        # prod(1 - p) so far
    sel = []
    while len(sel) < k and blocker.any_left():
        avail = np.flatnonzero(blocker.available)
        best_val, best_i = None, None
        for a in range(0, len(avail), chunk):
            cand = avail[a:a + chunk]
            newmiss = miss[:, None, :] * (1.0 - P[:, cand, :])       # (S, c, G)
            pg = 1.0 - newmiss
            readable = pg >= TARGET
            frac = readable.mean(axis=2)                              # (S, c)
            soft = pg.mean(axis=(0, 2))                               # (c,)
            e_thr = frac.mean(axis=0)
            if mode == "expected":
                primary = e_thr
            elif mode == "risk":
                outage_frac = 1.0 - frac
                tail = -np.sort(-outage_frac, axis=0)[:q].mean(axis=0)
                primary = e_thr - lam * tail
            elif mode == "maxmin":
                primary = frac.min(axis=0) + 1e-3 * e_thr
            else:
                raise ValueError(mode)
            val = primary + 1e-6 * soft                               # soft tie-break
            j = int(np.argmax(val))
            if best_val is None or val[j] > best_val:
                best_val, best_i = float(val[j]), int(cand[j])
        sel.append(best_i)
        miss = miss * (1.0 - P[:, best_i, :])
        blocker.take(best_i)
    return sel


def _random(scene, k, rng):
    blocker = _PositionBlocker(_Ctx(scene), scene.n_cand)
    sel = []
    while len(sel) < k and blocker.any_left():
        pick = int(rng.choice(np.flatnonzero(blocker.available)))
        sel.append(pick)
        blocker.take(pick)
    return sel


def select(method, k, scene, P_sel, seed=0):
    """Run one preregistered method at budget k on the selection tensor."""
    if method == "B0":
        ctx = make_ctx(scene, P_sel[:1])
        return select_nominal_greedy(ctx, scene.V, k)
    if method == "B1":
        ctx = make_ctx(scene, P_sel[:1])
        start = select_nominal_greedy(ctx, scene.V, k)
        return _coverage_redundancy(scene, k, start)
    if method == "B2":
        return _greedy_composite_fill(scene, k)
    if method == "B3":
        return _scenario_greedy(scene, P_sel, k, "expected")
    if method == "B4":
        return _scenario_greedy(scene, P_sel, k, "risk")
    if method == "B5":
        return select_reliability_greedy(make_ctx(scene, P_sel, w_risk=0.25), k)
    if method == "B5n":
        return select_reliability_greedy(
            make_ctx(scene, P_sel, w_risk=1.0 / len(scene.crit_idx)), k)
    if method == "B6":
        return _scenario_greedy(scene, P_sel, k, "maxmin")
    if method == "RND":
        return _random(scene, k, np.random.default_rng([7, seed, k]))
    raise ValueError(method)
