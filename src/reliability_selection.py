"""Reliability-aware camera placement selectors.

``selection_core.select_greedy_composite`` maximises coverage/quality/redundancy
on a **nominal** visibility matrix.  This module selects for the probability that
critical gauges stay readable under the uncertainty model in ``reliability.py``:
pose error, temporary occlusion, lighting shift, camera failure, and edge/network
limits.

It does **not** modify ``selection_core.py``.  ``ReliabilityContext`` subclasses
``SelectionContext``, and ``_PositionBlocker`` is reused by import, so the
distinct-physical-position constraint is preserved and every existing selector
and test behaves exactly as before.

The risk-sensitive objective::

    J(S) =  w_expected * E[critical_readability(S)]
          + w_service  * P(all critical gauges >= target | S)
          + w_n1       * N1_resilience(S)
          - w_risk     * CVaR_alpha(critical_outage(S))
          - w_cost     * normalized_deployment_cost(S)

**No approximation guarantee is claimed.**  The objective contains a CVaR term
and an N-1 ``min`` term; neither is submodular in general, so the greedy selector
here is a heuristic with no proven bound.  The only optimality statements made
anywhere in this work package are gaps measured against
:func:`exhaustive_oracle_reliability` on reduced instances.

Pure numpy + stdlib; runs under the system interpreter.
"""

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from reliability import (
    P_SOURCE_VISIBILITY,
    UncertaintyConfig,
    combine_cameras,
    cvar,
    scenario_probability,
)
from selection_core import SelectionContext, _PositionBlocker

__all__ = [
    "ReliabilityContext",
    "reliability_objective",
    "select_reliability_greedy",
    "select_nominal_greedy",
    "select_random_feasible",
    "select_two_stage",
    "select_min_cost_constrained",
    "exhaustive_oracle_reliability",
    "RELIABILITY_SELECTORS",
    "EXHAUSTIVE_MAX_COMBINATIONS",
]

#: Hard guard on the exact oracle -- the documented scale limit above which no
#: optimality claim may be made.
EXHAUSTIVE_MAX_COMBINATIONS = 500_000


@dataclass
class ReliabilityContext(SelectionContext):
    """``SelectionContext`` plus everything the risk-sensitive objective needs.

    ``P_scenarios`` is a precomputed ``(n_scenarios, n_candidates, n_gauges)``
    tensor of per-camera reading probabilities under each scenario.  Precomputing
    it once is what makes greedy tractable: each marginal-gain evaluation is then
    pure numpy over that tensor.
    """

    P_scenarios: np.ndarray = None
    failure_groups: np.ndarray = None
    critical_indices: tuple = ()
    weights_per_gauge: np.ndarray = None
    targets_per_gauge: np.ndarray = None
    costs: np.ndarray = None

    w_expected: float = 1.0
    w_service: float = 1.0
    w_n1: float = 1.0
    w_risk: float = 0.5
    w_cost: float = 0.0
    cvar_alpha: float = 0.2
    rho: float = 0.0
    cost_scale: float = 1.0
    p_source: str = P_SOURCE_VISIBILITY

    def __post_init__(self):
        super().__post_init__()
        if self.P_scenarios is None:
            raise ValueError("ReliabilityContext needs P_scenarios")
        self.P_scenarios = np.asarray(self.P_scenarios, dtype=np.float64)
        n_gauges = self.P_scenarios.shape[2]
        if self.weights_per_gauge is None:
            self.weights_per_gauge = np.ones(n_gauges, dtype=np.float64)
        if self.targets_per_gauge is None:
            self.targets_per_gauge = np.full(n_gauges, self.tau, dtype=np.float64)
        if self.costs is None:
            self.costs = np.zeros(len(self.pos_ids), dtype=np.float64)
        self.weights_per_gauge = np.asarray(self.weights_per_gauge, dtype=np.float64)
        self.targets_per_gauge = np.asarray(self.targets_per_gauge, dtype=np.float64)
        self.costs = np.asarray(self.costs, dtype=np.float64)
        if not self.critical_indices:
            self.critical_indices = tuple(range(n_gauges))

    @property
    def n_scenarios(self):
        return self.P_scenarios.shape[0]

    def total_cost(self, indices):
        idx = [int(i) for i in indices]
        return float(self.costs[idx].sum()) if idx else 0.0


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------

def _per_scenario_gauge_probability(ctx: ReliabilityContext, selected):
    """``(n_scenarios, n_gauges)`` P(gauge readable) for a selection.

    Vectorized over scenarios.  With ``rho = 0`` this is the independent
    combination ``1 - prod(1 - p)``; with ``rho > 0`` it falls back to the
    per-scenario correlated path in :func:`reliability.combine_cameras`.
    """
    sel = [int(i) for i in selected]
    if not sel:
        return np.zeros((ctx.n_scenarios, ctx.P_scenarios.shape[2]))
    if ctx.rho <= 0 or ctx.failure_groups is None:
        sub = ctx.P_scenarios[:, sel, :]
        return np.clip(1.0 - np.prod(1.0 - sub, axis=1), 0.0, 1.0)
    return np.stack([
        combine_cameras(ctx.P_scenarios[s], sel, groups=ctx.failure_groups,
                        rho=ctx.rho)
        for s in range(ctx.n_scenarios)
    ], axis=0)


def _objective_terms(ctx: ReliabilityContext, selected, include_n1=True):
    """The five objective terms, each reported separately for auditability."""
    sel = [int(i) for i in selected]
    crit = list(ctx.critical_indices)
    pg = _per_scenario_gauge_probability(ctx, sel)        # (S, G)

    wsum = float(ctx.weights_per_gauge.sum()) or 1.0
    expected = float((pg * ctx.weights_per_gauge[None, :]).sum(axis=1).mean() / wsum)

    readable = pg >= ctx.targets_per_gauge[None, :]
    service = float(readable[:, crit].all(axis=1).mean()) if crit else 0.0
    outage = (len(crit) - readable[:, crit].sum(axis=1)).astype(np.float64) \
        if crit else np.zeros(ctx.n_scenarios)
    risk = cvar(outage, ctx.cvar_alpha)

    n1 = 0.0
    if include_n1 and len(sel) >= 2 and crit:
        worst = np.ones(ctx.n_scenarios)
        for c in sel:
            remaining = [i for i in sel if i != c]
            pg_r = _per_scenario_gauge_probability(ctx, remaining)
            ok = (pg_r >= ctx.targets_per_gauge[None, :])[:, crit].all(axis=1)
            worst = np.minimum(worst, ok.astype(np.float64))
        n1 = float(worst.mean())

    cost = ctx.total_cost(sel) / max(ctx.cost_scale, 1e-9)
    return {"expected": expected, "service": service, "n1": n1,
            "cvar_outage": risk, "cost": cost}


def reliability_objective(ctx: ReliabilityContext, selected, include_n1=True):
    """Scalar risk-sensitive objective ``J(S)``."""
    t = _objective_terms(ctx, selected, include_n1)
    return (ctx.w_expected * t["expected"]
            + ctx.w_service * t["service"]
            + ctx.w_n1 * t["n1"]
            - ctx.w_risk * t["cvar_outage"]
            - ctx.w_cost * t["cost"])


# ---------------------------------------------------------------------------
# Selectors
# ---------------------------------------------------------------------------

def select_reliability_greedy(ctx: ReliabilityContext, max_cameras,
                              budget=float("inf"), n1_every_step=False):
    """Greedy on marginal gain in ``J``.  Deterministic; heuristic, not optimal.

    ``n1_every_step=False`` (default) omits the expensive N-1 term while ranking
    candidates and applies it only to score the finished set.  N-1 is a ``min``
    over the *selected* cameras, so it is near-meaningless for a partial set of
    one, and evaluating it per candidate per step costs an extra O(K) passes.
    Setting it True is slower and available for comparison.
    """
    n_cand = ctx.P_scenarios.shape[1]
    blocker = _PositionBlocker(ctx, n_cand)
    selected, spent = [], 0.0
    current = reliability_objective(ctx, selected, include_n1=False)

    while len(selected) < max_cameras and blocker.any_left():
        available = np.flatnonzero(blocker.available)
        affordable = [i for i in available
                      if spent + float(ctx.costs[i]) <= budget + 1e-12]
        if not affordable:
            break
        if not n1_every_step and (ctx.rho <= 0 or ctx.failure_groups is None):
            best_i, best_val = _best_candidate_vectorized(ctx, selected, affordable)
            if best_i is None or best_val <= current + 1e-12:
                break
        else:
            best_i, best_val = None, current
            for i in affordable:
                val = reliability_objective(ctx, selected + [int(i)],
                                            include_n1=n1_every_step)
                if val > best_val + 1e-12:
                    best_i, best_val = int(i), val
            if best_i is None:
                break
        selected.append(best_i)
        spent += float(ctx.costs[best_i])
        current = best_val
        blocker.take(best_i)
    return selected


def _best_candidate_vectorized(ctx: ReliabilityContext, selected, affordable):
    """Best next candidate, scoring every candidate at once.

    Independent combination is incremental::

        P_new = 1 - (1 - P_current) * (1 - p_candidate)

    so the whole candidate set can be scored in a handful of array operations
    instead of one Python-level objective call each.  On the real scene that is
    2,130 candidates per greedy step; the loop version is minutes, this is
    milliseconds.  Restricted to the ``rho = 0``, no-N-1 ranking path, which is
    the default; the correlated and N-1-every-step paths fall back to the exact
    loop above.
    """
    cand = np.asarray(affordable, dtype=np.int64)
    if cand.size == 0:
        return None, -np.inf
    crit = list(ctx.critical_indices)
    S = ctx.n_scenarios

    if selected:
        cur = np.clip(1.0 - np.prod(1.0 - ctx.P_scenarios[:, selected, :], axis=1),
                      0.0, 1.0)                                  # (S, G)
    else:
        cur = np.zeros((S, ctx.P_scenarios.shape[2]), dtype=np.float64)

    # (S, C, G): probability per scenario/candidate/gauge after adding candidate
    pg = 1.0 - (1.0 - cur)[:, None, :] * (1.0 - ctx.P_scenarios[:, cand, :])
    np.clip(pg, 0.0, 1.0, out=pg)

    wsum = float(ctx.weights_per_gauge.sum()) or 1.0
    expected = (pg * ctx.weights_per_gauge[None, None, :]).sum(axis=2).mean(axis=0) / wsum

    readable = pg >= ctx.targets_per_gauge[None, None, :]
    crit_readable = readable[:, :, crit] if crit else readable[:, :, :0]
    service = crit_readable.all(axis=2).mean(axis=0) if crit else np.zeros(len(cand))
    outage = (len(crit) - crit_readable.sum(axis=2)).astype(np.float64) \
        if crit else np.zeros((S, len(cand)))

    k = max(1, int(math.ceil(ctx.cvar_alpha * S)))
    worst = np.sort(outage, axis=0)[::-1][:k]
    risk = worst.mean(axis=0)

    cost = (ctx.total_cost(selected) + ctx.costs[cand]) / max(ctx.cost_scale, 1e-9)
    vals = (ctx.w_expected * expected + ctx.w_service * service
            - ctx.w_risk * risk - ctx.w_cost * cost)
    best = int(np.argmax(vals))
    return int(cand[best]), float(vals[best])


def select_nominal_greedy(ctx: ReliabilityContext, V_nominal, max_cameras,
                          budget=float("inf")):
    """The incumbent objective, so it can be evaluated under the same scenarios.

    Maximises nominal coverage of the critical gauges with no uncertainty model
    at all -- which is precisely the baseline this work package exists to test.
    """
    V = np.asarray(V_nominal, dtype=np.float64)
    n_cand = V.shape[0]
    crit = list(ctx.critical_indices)
    blocker = _PositionBlocker(ctx, n_cand)
    best = np.zeros(V.shape[1])
    selected, spent = [], 0.0

    while len(selected) < max_cameras and blocker.any_left():
        available = np.flatnonzero(blocker.available)
        affordable = [i for i in available
                      if spent + float(ctx.costs[i]) <= budget + 1e-12]
        if not affordable:
            break
        base = float((best[crit] >= ctx.tau).sum()) if crit else 0.0
        cov_gain, qual = [], []
        for i in affordable:
            nb = np.maximum(best, V[i])
            cov_gain.append(float((nb[crit] >= ctx.tau).sum()) - base)
            qual.append(float(nb[crit].sum()))
        cov_gain = np.asarray(cov_gain)
        # Stop when no candidate adds coverage.  Quality is only a tie-break
        # AMONG candidates that add coverage -- using it as an additive bonus
        # would keep the incumbent selecting after saturation, which is exactly
        # the behaviour this baseline is supposed to exhibit (and not exhibit
        # accidentally).
        if cov_gain.max() <= 1e-12:
            break
        best_gain = cov_gain.max()
        tied = [k for k in range(len(affordable))
                if cov_gain[k] >= best_gain - 1e-12]
        pick = int(affordable[max(tied, key=lambda k: qual[k])])
        selected.append(pick)
        spent += float(ctx.costs[pick])
        best = np.maximum(best, V[pick])
        blocker.take(pick)
    return selected


def select_random_feasible(ctx: ReliabilityContext, max_cameras,
                           budget=float("inf")):
    """Uniformly random feasible selection -- the honest lower bound."""
    n_cand = ctx.P_scenarios.shape[1]
    blocker = _PositionBlocker(ctx, n_cand)
    selected, spent = [], 0.0
    while len(selected) < max_cameras and blocker.any_left():
        pool = [i for i in np.flatnonzero(blocker.available)
                if spent + float(ctx.costs[i]) <= budget + 1e-12]
        if not pool:
            break
        pick = int(ctx.rng.choice(pool))
        selected.append(pick)
        spent += float(ctx.costs[pick])
        blocker.take(pick)
    return selected


def select_two_stage(ctx: ReliabilityContext, V_nominal, max_cameras,
                     nominal_fraction=0.6, budget=float("inf")):
    """Stage 1: nominal coverage.  Stage 2: augment for N-1 resilience.

    A cheap middle ground between the two extremes -- it buys coverage first,
    then spends what remains specifically on making the critical set survive a
    single camera loss.
    """
    k_nominal = max(1, int(round(nominal_fraction * max_cameras)))
    selected = select_nominal_greedy(ctx, V_nominal, k_nominal, budget)
    spent = ctx.total_cost(selected)

    n_cand = ctx.P_scenarios.shape[1]
    blocker = _PositionBlocker(ctx, n_cand)
    for i in selected:
        blocker.take(i)

    while len(selected) < max_cameras and blocker.any_left():
        available = np.flatnonzero(blocker.available)
        affordable = [i for i in available
                      if spent + float(ctx.costs[i]) <= budget + 1e-12]
        if not affordable:
            break
        base = _objective_terms(ctx, selected, include_n1=True)["n1"]
        best_i, best_gain = None, 0.0
        for i in affordable:
            t = _objective_terms(ctx, selected + [int(i)], include_n1=True)
            gain = t["n1"] - base
            if gain > best_gain + 1e-12:
                best_i, best_gain = int(i), gain
        if best_i is None:
            # No candidate improves N-1; fall back to expected readability so the
            # remaining budget is not simply discarded.
            best_i = int(max(affordable, key=lambda i: reliability_objective(
                ctx, selected + [int(i)], include_n1=False)))
        selected.append(best_i)
        spent += float(ctx.costs[best_i])
        blocker.take(best_i)
    return selected


def select_min_cost_constrained(ctx: ReliabilityContext, max_cameras,
                                target_service=0.9, target_n1=0.0):
    """Minimize deployment cost subject to service and N-1 targets.

    Greedy on objective-gain per unit cost, stopping once both targets are met.
    The returned selection may fail the targets -- the caller must check the
    reported values rather than assume feasibility.
    """
    n_cand = ctx.P_scenarios.shape[1]
    blocker = _PositionBlocker(ctx, n_cand)
    selected = []

    while len(selected) < max_cameras and blocker.any_left():
        t = _objective_terms(ctx, selected, include_n1=True)
        if t["service"] >= target_service and t["n1"] >= target_n1 and selected:
            break
        available = np.flatnonzero(blocker.available)
        best_i, best_ratio = None, 0.0
        base = reliability_objective(ctx, selected, include_n1=False)
        for i in available:
            gain = reliability_objective(ctx, selected + [int(i)],
                                         include_n1=False) - base
            if gain <= 1e-12:
                continue
            c = float(ctx.costs[i])
            ratio = gain / c if c > 1e-12 else gain * 1e6
            if ratio > best_ratio:
                best_i, best_ratio = int(i), ratio
        if best_i is None:
            break
        selected.append(best_i)
        blocker.take(best_i)
    return selected


RELIABILITY_SELECTORS = {
    "ReliabilityGreedy": select_reliability_greedy,
    "NominalGreedy": select_nominal_greedy,
    "TwoStage": select_two_stage,
    "RandomFeasible": select_random_feasible,
    "MinCostConstrained": select_min_cost_constrained,
}


# ---------------------------------------------------------------------------
# Exact baseline
# ---------------------------------------------------------------------------

def _distinct_positions(indices, ctx):
    ids = [int(ctx.pos_ids[i]) for i in indices]
    if len(set(ids)) != len(ids):
        return False
    if ctx.min_distance > 0.0:
        pts = ctx.positions[list(indices)]
        for a in range(len(pts)):
            for b in range(a + 1, len(pts)):
                if np.linalg.norm(pts[a] - pts[b]) < ctx.min_distance:
                    return False
    return True


def exhaustive_oracle_reliability(ctx: ReliabilityContext, max_cameras,
                                  budget=float("inf"),
                                  max_combinations=EXHAUSTIVE_MAX_COMBINATIONS):
    """Exact best selection by enumeration -- reduced instances only.

    Refuses instances above ``max_combinations`` rather than running for hours.
    That ceiling is the documented scale limit, and **optimality must not be
    claimed above it** -- the greedy selector has no proven bound under this
    objective.

    Returns ``(best_indices, best_objective)``.
    """
    n = ctx.P_scenarios.shape[1]
    k_max = min(max_cameras, n)
    total = sum(math.comb(n, k) for k in range(1, k_max + 1))
    if total > max_combinations:
        raise ValueError(
            f"exhaustive_oracle_reliability refused: {total} combinations for "
            f"n={n}, k<={max_cameras} exceeds max_combinations={max_combinations}. "
            "This is the documented scale limit; reduce the instance rather than "
            "claiming optimality above it."
        )

    best_idx, best_val = [], -np.inf
    for k in range(1, k_max + 1):
        for combo in itertools.combinations(range(n), k):
            if ctx.total_cost(combo) > budget + 1e-12:
                continue
            if not _distinct_positions(combo, ctx):
                continue
            val = reliability_objective(ctx, list(combo), include_n1=True)
            if val > best_val + 1e-15:
                best_idx, best_val = list(combo), val
    return best_idx, float(best_val)


# ---------------------------------------------------------------------------
# Helper: build the scenario tensor once
# ---------------------------------------------------------------------------

def build_scenario_tensor(P_base, scenarios, cfg: UncertaintyConfig):
    """``(n_scenarios, n_candidates, n_gauges)`` probabilities.

    Resource limits are deliberately **not** applied here -- they depend on which
    cameras are selected, so they are applied per-selection inside
    :func:`reliability.scenario_probability`.  For the tensor used by greedy this
    means resource effects are approximated as absent during ranking and applied
    exactly when a selection is scored; that approximation is recorded in the
    experiment metadata.
    """
    return np.stack([scenario_probability(P_base, s, cfg, selected=None)
                     for s in scenarios], axis=0)
