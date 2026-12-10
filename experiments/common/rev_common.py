"""Shared infrastructure for the IoTJ major-revision experiments.

Everything here runs under plain python3 + numpy.

Design (see docs/PREREGISTRATION.md):

* Candidate set CS-v1 = the submitted 2,130-pose shortlist of
  ``visibility_export.npz`` (poses reading >= 1 gauge at tau).
* Scenario model ``as_submitted`` reproduces gauge_exp_11 exactly (yaw-derived
  gauge normals).  ``corrected`` uses the dial normals extracted from the mesh
  (``gauge_geometry_with_normals.npz``).
* Selection scenarios and held-out evaluation scenarios come from disjoint seed
  streams: selection ``seed = 1000 + r``, evaluation ``seed = 2000 + r``.  The
  submitted run used ``seed = 0`` for both (in-sample).
* Metrics are computed by a vectorized evaluator on the scenario tensor,
  verified against ``reliability.evaluate_reliability``.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(REPO, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
import paths  # noqa: E402  (repository-relative data locations; env-overridable)

VIS_EXPORT = str(paths.CS_V1)
GEO_YAW = str(paths.GEO_YAW)
GEO_NORMALS = str(paths.GEO_NORMALS)

TAU = 0.5
CVAR_ALPHA = 0.2
SEL_SEED_BASE = 1000
EVAL_SEED_BASE = 2000

# Submitted-run uncertainty magnitudes (reliability_uncertainty_config.json).
NOMINAL_UNCERTAINTY = dict(
    position_error_sigma_m=0.02, yaw_error_sigma_deg=2.0,
    occlusion_probability=0.05, occlusion_zone_probability=0.05,
    failure_probability=0.02,
    lighting_conditions=(("nominal", 0.7), ("dim", 0.15), ("glare", 0.10),
                         ("low_contrast", 0.05)),
)


def git_commit():
    try:
        out = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", REPO, "status", "--porcelain"],
                               capture_output=True, text=True).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except Exception:  # pragma: no cover
        return "unknown"


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def stable_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Scene / candidate set
# ---------------------------------------------------------------------------

@dataclass
class Scene:
    cs_id: str
    V_full: np.ndarray          # (n_poses, n_gauges)
    idx: np.ndarray             # shortlist indices into V_full
    V: np.ndarray               # (n_cand, n_gauges)
    pos_ids: np.ndarray         # (n_cand,)
    positions: np.ndarray       # (n_cand, 3)
    yaws: np.ndarray            # (n_cand,)
    gauge_paths: list
    centers: np.ndarray
    diameter: np.ndarray
    normals_yaw: np.ndarray
    normals_mesh: np.ndarray
    rcfg: object
    crit: list                  # GaugeCriticality list
    crit_idx: np.ndarray        # critical gauge indices
    pos_ids_full: np.ndarray
    source_hash: str

    @property
    def n_cand(self):
        return self.V.shape[0]

    @property
    def n_gauges(self):
        return self.V.shape[1]

    def normals(self, model):
        return self.normals_yaw if model == "as_submitted" else self.normals_mesh


def load_scene_cs_v1(vis_export=VIS_EXPORT, cs_id="CS-v1", cap=2500):
    """cap=2500 reproduces the submitted shortlist; pass cap=None for no cap (CS-v2)."""
    from iot_selection_data import load_gauge_geometry_full, load_visibility_export
    from readability import (ReadabilityConfig, gauge_diameter_from_extents,
                             gauge_normals_from_yaw)
    from reliability import default_criticality
    from gauge_exp_11_reliability import shortlist

    export = load_visibility_export(cache_path=vis_export)
    geo = load_gauge_geometry_full(GEO_YAW)
    geo_n = np.load(GEO_NORMALS, allow_pickle=True)
    paths = [str(p) for p in export.gauge_paths]
    index = {str(p): i for i, p in enumerate(geo["gauge_paths"])}
    order = np.array([index[p] for p in paths], dtype=np.int64)
    index_n = {str(p): i for i, p in enumerate(geo_n["gauge_paths"])}
    order_n = np.array([index_n[p] for p in paths], dtype=np.int64)

    V_full = np.asarray(export.V, dtype=np.float64)
    idx = shortlist(V_full, TAU, 10**9 if cap is None else cap)
    crit = default_criticality(paths, V_full, TAU)
    crit_idx = np.array([c.gauge_index for c in crit if c.critical], dtype=np.int64)
    return Scene(
        cs_id=cs_id, V_full=V_full, idx=idx, V=V_full[idx],
        pos_ids=np.asarray(export.pos_ids)[idx],
        positions=np.asarray(export.positions, dtype=np.float64)[idx],
        yaws=np.asarray(export.yaws, dtype=np.float64)[idx],
        gauge_paths=paths, centers=geo["centers"][order],
        diameter=gauge_diameter_from_extents(geo["extents"][order]),
        normals_yaw=gauge_normals_from_yaw(geo["gauge_yaw_deg"][order]),
        normals_mesh=np.asarray(geo_n["gauge_normals"], dtype=np.float64)[order_n],
        rcfg=ReadabilityConfig(), crit=crit, crit_idx=crit_idx,
        pos_ids_full=np.asarray(export.pos_ids), source_hash=sha256_file(vis_export)[:16],
    )


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------

def make_config(seed, n_scenarios, **overrides):
    from reliability import FAILURE_INDEPENDENT, FAILURE_NONE, UncertaintyConfig
    kw = dict(NOMINAL_UNCERTAINTY)
    kw.update(overrides)
    fp = kw.get("failure_probability", 0.0)
    kw.setdefault("failure_mode", FAILURE_INDEPENDENT if fp > 0 else FAILURE_NONE)
    if fp <= 0:
        kw["failure_mode"] = FAILURE_NONE
    kw["seed"] = int(seed)
    kw["n_scenarios"] = int(n_scenarios)
    return UncertaintyConfig(**kw)


def scenario_tensor(scene: Scene, cfg, model="corrected", dtype=np.float32,
                    return_scenarios=False):
    """``(S, n_cand, n_gauges)`` per-pair visibility-survival probability."""
    from reliability import base_probability, generate_scenarios
    from reliability_selection import build_scenario_tensor
    scen = generate_scenarios(cfg, scene.positions, scene.yaws, scene.n_gauges,
                              scene.centers, scene.normals(model), scene.diameter,
                              scene.rcfg)
    P_base, _ = base_probability(scene.V)
    P = build_scenario_tensor(P_base, scen, cfg).astype(dtype, copy=False)
    if return_scenarios:
        return P, scen
    del scen
    return P


def scenario_tensor_chunked(scene, cfg, model="corrected", chunk=100, dtype=np.float32):
    """Same as scenario_tensor, built in chunks of scenarios to bound memory.

    Scenario s always uses ``default_rng([cfg.seed, s])`` so chunking does not
    change the draws.  Zone labels depend only on ``cfg.seed`` and positions.
    """
    from reliability import base_probability, generate_scenarios
    from reliability_selection import build_scenario_tensor
    S = int(cfg.n_scenarios)
    out = np.empty((S, scene.n_cand, scene.n_gauges), dtype=dtype)
    P_base, _ = base_probability(scene.V)
    for a in range(0, S, chunk):
        b = min(S, a + chunk)
        # generate_scenarios always starts at s=0; generate b and keep [a:b].
        # To avoid O(S^2) we instead monkey-patch via an offset config.
        scen = _generate_range(cfg, scene, model, a, b)
        out[a:b] = build_scenario_tensor(P_base, scen, cfg).astype(dtype, copy=False)
        del scen
    return out


def _generate_range(cfg, scene, model, a, b):
    """generate_scenarios for scenario ids [a, b) with identical draws."""
    import reliability as R
    orig = R.np.random.default_rng

    # generate_scenarios calls default_rng(cfg.seed), default_rng(cfg.seed+1)
    # (zones/groups) and default_rng([cfg.seed, s]) per scenario.  We shift s.
    def shifted(arg=None):
        if isinstance(arg, list) and len(arg) == 2:
            return orig([arg[0], arg[1] + a])
        return orig(arg)

    sub = replace(cfg, n_scenarios=b - a)
    R.np.random.default_rng = shifted
    try:
        scen = R.generate_scenarios(sub, scene.positions, scene.yaws, scene.n_gauges,
                                    scene.centers, scene.normals(model),
                                    scene.diameter, scene.rcfg)
    finally:
        R.np.random.default_rng = orig
    for k, sc in enumerate(scen):
        sc.scenario_id = a + k
    return scen


# ---------------------------------------------------------------------------
# Vectorized evaluation
# ---------------------------------------------------------------------------

def combine(P_sel):
    """noisy-OR over the camera axis: (S, k, G) -> (S, G)."""
    if P_sel.shape[1] == 0:
        return np.zeros((P_sel.shape[0], P_sel.shape[2]), dtype=np.float64)
    return 1.0 - np.prod(1.0 - P_sel.astype(np.float64), axis=1)


def cvar_upper(x, alpha=CVAR_ALPHA):
    x = np.sort(np.asarray(x, dtype=np.float64))[::-1]
    n = max(1, int(np.ceil(alpha * len(x))))
    return float(x[:n].mean())


def evaluate(P, sel, scene: Scene, crit_idx=None, target=0.5, alpha=CVAR_ALPHA,
             achievable_idx=None):
    """Metrics of a selection on scenario tensor P (S, n_cand, G).

    Mirrors reliability.evaluate_reliability (independent combination, rho=0,
    unconstrained resources).
    """
    sel = [int(i) for i in sel]
    crit_idx = scene.crit_idx if crit_idx is None else np.asarray(crit_idx)
    nc = len(crit_idx)
    S = P.shape[0]
    Psel = P[:, sel, :][:, :, crit_idx]
    pg = combine(Psel)                          # (S, nc)
    readable = pg >= target
    frac = readable.mean(axis=1)
    outage = nc - readable.sum(axis=1)
    nominal = float(((scene.V[sel][:, crit_idx] >= TAU).any(axis=0)).mean()) if sel else 0.0

    def n1(cols):
        if len(sel) == 0:
            return np.zeros(S, dtype=bool)
        sub = Psel[:, :, cols].astype(np.float64)
        ok = np.ones(S, dtype=bool)
        for c in range(len(sel)):
            rest = np.delete(sub, c, axis=1)
            r = (1.0 - np.prod(1.0 - rest, axis=1)) >= target if rest.shape[1] else np.zeros((S, len(cols)), bool)
            ok &= r.all(axis=1)
        return ok

    if achievable_idx is None:
        achievable_cols = np.arange(nc)
    else:
        pos = {g: i for i, g in enumerate(crit_idx)}
        achievable_cols = np.array([pos[g] for g in achievable_idx if g in pos], dtype=np.int64)
    n1_all = n1(np.arange(nc))
    n1_ach = n1(achievable_cols)
    return dict(
        n_devices=len(sel),
        n_distinct_positions=int(len(np.unique(scene.pos_ids[sel]))) if sel else 0,
        nominal_coverage=nominal,
        expected_coverage=float(frac.mean()),
        worst_case_coverage=float(frac.min()),
        cvar_outage=cvar_upper(outage, alpha),
        expected_outage=float(outage.mean()),
        service_probability=float(readable.all(axis=1).mean()),
        service_achievable=float(readable[:, achievable_cols].all(axis=1).mean()),
        n1_resilience=float(n1_all.mean()),
        n1_achievable=float(n1_ach.mean()),
        n_achievable=int(len(achievable_cols)),
        per_scenario_coverage=frac,
        per_scenario_outage=outage,
    )


def supporting_positions(scene: Scene, V_full=None, pos_ids_full=None):
    """Distinct supporting positions per critical gauge (V >= tau)."""
    V_full = scene.V_full if V_full is None else V_full
    pos_ids_full = scene.pos_ids_full if pos_ids_full is None else pos_ids_full
    out = {}
    for g in scene.crit_idx:
        rows = np.flatnonzero(V_full[:, g] >= TAU)
        out[int(g)] = int(len(np.unique(pos_ids_full[rows])))
    return out


def achievable_gauges(scene: Scene):
    sp = supporting_positions(scene)
    return np.array([g for g, n in sp.items() if n >= 2], dtype=np.int64)


# ---------------------------------------------------------------------------
# t-quantiles (two-sided 95 %) -- no scipy on target host
# ---------------------------------------------------------------------------

_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
         8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160,
         14: 2.145, 15: 2.131, 19: 2.093, 24: 2.064, 29: 2.045, 49: 2.010,
         99: 1.984}


def t975(df):
    if df in _T975:
        return _T975[df]
    keys = sorted(_T975)
    for k in keys:
        if k >= df:
            return _T975[k]
    return 1.96


def mean_ci(x):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    m = float(x.mean())
    if n < 2:
        return m, float("nan"), float("nan")
    h = t975(n - 1) * float(x.std(ddof=1)) / np.sqrt(n)
    return m, m - h, m + h


def classify(diff_values, higher_is_better=True):
    """'better' / 'worse' / 'inconclusive' for paired per-seed differences
    (method minus comparator)."""
    m, lo, hi = mean_ci(diff_values)
    if np.isnan(lo):
        return "inconclusive"
    if lo > 0:
        return "better" if higher_is_better else "worse"
    if hi < 0:
        return "worse" if higher_is_better else "better"
    return "inconclusive"


def run_stamp(**extra):
    d = dict(git_commit=git_commit(), time=time.strftime("%Y-%m-%dT%H:%M:%S"),
             python=sys.version.split()[0], numpy=np.__version__,
             p_source="visibility_proxy",
             p_source_meaning="probability the GEOMETRY survives the modelled "
                              "disturbances; NOT a validated reading probability")
    d.update(extra)
    return d
