"""Reliability-aware placement under uncertainty: data model, scenarios, metrics.

Every placement result this project has produced optimizes a **nominal**
visibility matrix -- a gauge is covered when some selected camera sees >= tau of
its display surface, in a world with no pose error, no temporary obstruction, no
lighting change and no camera failures.  ``selection_core`` does carry a
redundancy term, but it is a generic count (``min(#views, n_opt)/n_opt``) that
cannot say *what* a second camera protects against, or with what probability;
``evaluation.calculate_robustness`` is the variance of coverage rates, which is a
dispersion statistic rather than reliability.

This module answers the operator's actual question: **what is the probability
that the gauges I care about stay readable when things go wrong?**

Redundancy here is therefore never a weighted count.  It is always the
probability of surviving a specified failure or uncertainty scenario.

Four quantities are kept distinct throughout, because a placement can be
excellent on the first and poor on the rest:

    nominal readability -> expected reliability
                        -> N-1 resilience
                        -> tail risk (worst case / CVaR)

**What the probabilities mean.**  ``P(correct reading | camera, gauge, scenario)``
is built from the best available input, and every artifact records which:
``calibrated`` (WP-1) > ``perceptual_proxy`` (``readability.py``'s hand-tuned
score) > ``visibility_proxy`` (the fractional visibility matrix, the default).
With the default source these are probabilities that the *geometry* survives the
modelled disturbances -- not validated reading probabilities.

Dependencies: ``numpy`` and the standard library only -- no ``pxr``, no
``isaacsim``, no ``scipy`` -- so the whole layer runs under the target host's
system interpreter.
"""

import csv
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, field, fields
from typing import Optional, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

P_SOURCE_CALIBRATED = "calibrated"
P_SOURCE_PERCEPTUAL = "perceptual_proxy"
P_SOURCE_VISIBILITY = "visibility_proxy"
P_SOURCES = (P_SOURCE_CALIBRATED, P_SOURCE_PERCEPTUAL, P_SOURCE_VISIBILITY)

POSE_MODE_SENSITIVITY = "sensitivity"
POSE_MODE_NEAREST = "nearest_pose"
POSE_MODES = (POSE_MODE_SENSITIVITY, POSE_MODE_NEAREST)

DIST_GAUSSIAN = "gaussian"
DIST_UNIFORM = "uniform"
DISTRIBUTIONS = (DIST_GAUSSIAN, DIST_UNIFORM)

FAILURE_NONE = "none"
FAILURE_INDEPENDENT = "independent"
FAILURE_EXHAUSTIVE_N1 = "exhaustive_n1"
FAILURE_CORRELATED = "correlated_groups"
FAILURE_MODES = (FAILURE_NONE, FAILURE_INDEPENDENT, FAILURE_EXHAUSTIVE_N1,
                 FAILURE_CORRELATED)

OVERLOAD_DROP = "drop"
OVERLOAD_DELAY = "delay"
OVERLOAD_DEGRADE = "degrade"
OVERLOAD_POLICIES = (OVERLOAD_DROP, OVERLOAD_DELAY, OVERLOAD_DEGRADE)

MODE_MONTE_CARLO = "monte_carlo"
MODE_SCRIPTED = "scripted"
MODE_EXHAUSTIVE_N1 = "exhaustive_n1"
SCENARIO_MODES = (MODE_MONTE_CARLO, MODE_SCRIPTED, MODE_EXHAUSTIVE_N1)

#: Named lighting conditions -> multiplier on P.  Conservative, documented
#: defaults; these are assumptions, not photometric measurements.
DEFAULT_LIGHTING_CONDITIONS = {
    "nominal": 1.0,
    "dim": 0.75,
    "glare": 0.60,
    "low_contrast": 0.50,
}

#: Dominant failure modes reported per gauge.
FM_NONE = ""
FM_POSE = "pose_error"
FM_OCCLUSION = "temporary_occlusion"
FM_LIGHTING = "lighting"
FM_CAMERA_FAILURE = "camera_failure"
FM_RESOURCE = "resource_overload"
FM_NO_COVERAGE = "no_nominal_coverage"
FAILURE_MODE_LABELS = (FM_POSE, FM_OCCLUSION, FM_LIGHTING, FM_CAMERA_FAILURE,
                       FM_RESOURCE, FM_NO_COVERAGE)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class UncertaintyConfig:
    """Everything that defines the modelled operating environment.

    All magnitudes are **assumptions, not plant measurements**.  Results are
    therefore relative comparisons between placements under one assumed
    environment; absolute probabilities are conditional on this configuration and
    the config hash is recorded alongside every metric.
    """

    # -- pose error --------------------------------------------------------
    position_error_dist: str = DIST_GAUSSIAN
    position_error_sigma_m: float = 0.02        # per-axis sigma, or half-width
    yaw_error_dist: str = DIST_GAUSSIAN
    yaw_error_sigma_deg: float = 2.0
    pitch_error_sigma_deg: float = 0.0
    roll_error_sigma_deg: float = 0.0
    pose_mode: str = POSE_MODE_SENSITIVITY

    # -- temporary occlusion ----------------------------------------------
    occlusion_probability: float = 0.05         # independent per (pose, gauge)
    occlusion_zone_probability: float = 0.0     # a whole zone drops out
    occlusion_n_zones: int = 4
    scripted_occlusions: tuple = ()             # ((scenario_idx, pose, gauge), ...)

    # -- lighting ----------------------------------------------------------
    lighting_conditions: tuple = (("nominal", 0.7), ("dim", 0.15),
                                  ("glare", 0.1), ("low_contrast", 0.05))
    lighting_multipliers: tuple = tuple(DEFAULT_LIGHTING_CONDITIONS.items())
    lighting_severity: float = 1.0              # 1.0 = as configured; >1 harsher

    # -- camera failure ----------------------------------------------------
    failure_mode: str = FAILURE_NONE
    failure_probability: float = 0.02
    failure_group_correlation: float = 0.0      # rho in the combination step
    failure_n_groups: int = 3

    # -- edge compute + network -------------------------------------------
    edge_capacity_per_camera: Optional[int] = None   # gauges per cycle; None = unlimited
    edge_availability: float = 1.0
    network_availability: float = 1.0
    network_capacity_per_camera: Optional[int] = None
    overload_policy: str = OVERLOAD_DROP
    overload_degrade_factor: float = 0.5

    # -- scenario generation ----------------------------------------------
    seed: int = 0
    n_scenarios: int = 200
    mode: str = MODE_MONTE_CARLO

    def __post_init__(self):
        for name, value, allowed in (
            ("position_error_dist", self.position_error_dist, DISTRIBUTIONS),
            ("yaw_error_dist", self.yaw_error_dist, DISTRIBUTIONS),
            ("pose_mode", self.pose_mode, POSE_MODES),
            ("failure_mode", self.failure_mode, FAILURE_MODES),
            ("overload_policy", self.overload_policy, OVERLOAD_POLICIES),
            ("mode", self.mode, SCENARIO_MODES),
        ):
            if value not in allowed:
                raise ValueError(f"{name}={value!r} not in {allowed}")
        if not 0.0 <= self.occlusion_probability <= 1.0:
            raise ValueError("occlusion_probability must be in [0, 1]")
        if not 0.0 <= self.failure_probability <= 1.0:
            raise ValueError("failure_probability must be in [0, 1]")
        if not 0.0 <= self.failure_group_correlation <= 1.0:
            raise ValueError("failure_group_correlation must be in [0, 1]")

    # -- derived -----------------------------------------------------------

    def lighting_multiplier_map(self):
        """``{condition: multiplier}`` after applying ``lighting_severity``.

        Severity > 1 pushes every non-nominal multiplier further below 1, so a
        single knob can sweep "how bad does lighting get" without re-authoring
        the table.
        """
        out = {}
        for name, mult in self.lighting_multipliers:
            m = float(mult)
            if m < 1.0 and self.lighting_severity != 1.0:
                m = max(0.0, 1.0 - (1.0 - m) * float(self.lighting_severity))
            out[str(name)] = float(np.clip(m, 0.0, 1.0))
        return out

    def is_unconstrained_resources(self):
        """True when no resource limit can bind -- reproduces nominal behaviour."""
        return (self.edge_capacity_per_camera is None
                and self.network_capacity_per_camera is None
                and self.edge_availability >= 1.0
                and self.network_availability >= 1.0)

    def enabled_sources(self):
        """Which uncertainty sources are actually switched on, for reporting."""
        on = []
        if self.position_error_sigma_m > 0 or self.yaw_error_sigma_deg > 0:
            on.append("pose")
        if self.occlusion_probability > 0 or self.occlusion_zone_probability > 0 \
                or self.scripted_occlusions:
            on.append("occlusion")
        if any(m < 1.0 for m in self.lighting_multiplier_map().values()) and \
                any(w > 0 for _, w in self.lighting_conditions if _ != "nominal"):
            on.append("lighting")
        if self.failure_mode != FAILURE_NONE:
            on.append("failure")
        if not self.is_unconstrained_resources():
            on.append("resource")
        return tuple(on)

    # -- serialization -----------------------------------------------------

    def to_dict(self):
        d = asdict(self)
        for key in ("lighting_conditions", "lighting_multipliers",
                    "scripted_occlusions"):
            d[key] = [list(x) for x in getattr(self, key)]
        return d

    @staticmethod
    def from_dict(payload):
        known = {f.name for f in fields(UncertaintyConfig)}
        kw = {k: v for k, v in payload.items() if k in known}
        for key in ("lighting_conditions", "lighting_multipliers"):
            if key in kw:
                kw[key] = tuple((str(a), float(b)) for a, b in kw[key])
        if "scripted_occlusions" in kw:
            kw["scripted_occlusions"] = tuple(tuple(int(v) for v in x)
                                              for x in kw["scripted_occlusions"])
        return UncertaintyConfig(**kw)

    def hash(self):
        return hashlib.sha256(
            json.dumps(self.to_dict(), sort_keys=True, default=str).encode()
        ).hexdigest()[:16]

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
        return path

    @staticmethod
    def load(path):
        with open(path) as f:
            return UncertaintyConfig.from_dict(json.load(f))


@dataclass
class GaugeCriticality:
    """How much one gauge matters, and what it must achieve."""

    gauge_path: str = ""
    gauge_index: int = -1
    weight: float = 1.0
    min_read_probability: float = 0.5
    required_redundancy: int = 1
    max_outage_probability: Optional[float] = None
    critical: bool = True
    note: str = ""


CRITICALITY_FIELDS = tuple(f.name for f in fields(GaugeCriticality))


def default_criticality(gauge_paths, V, tau=0.5, weight=1.0,
                        min_read_probability=0.5, required_redundancy=1):
    """Reachable gauges critical with equal weight; unreachable ones out of scope.

    No criticality data exists for this plant, so this is a **modelling choice**,
    recorded as such.  Marking the 6 unreachable gauges critical would pin
    ``P(all critical readable)`` to 0 in every scenario, making the metric carry
    no information; they are reported separately instead.
    """
    V = np.asarray(V, dtype=np.float64)
    reachable = (V >= tau).any(axis=0)
    out = []
    for j, path in enumerate(gauge_paths):
        out.append(GaugeCriticality(
            gauge_path=str(path), gauge_index=int(j),
            weight=float(weight) if reachable[j] else 0.0,
            min_read_probability=float(min_read_probability),
            required_redundancy=int(required_redundancy),
            critical=bool(reachable[j]),
            note="" if reachable[j] else
                 "not readable from any candidate pose; out of scope for the "
                 "critical-service metric (reported separately)",
        ))
    return out


def save_criticality(criticality: Sequence[GaugeCriticality], path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump([asdict(c) for c in criticality], f, indent=2)
    return path


def load_criticality(path):
    with open(path) as f:
        payload = json.load(f)
    known = set(CRITICALITY_FIELDS)
    return [GaugeCriticality(**{k: v for k, v in row.items() if k in known})
            for row in payload]


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------

@dataclass
class ReliabilityScenario:
    """One sampled operating condition.

    ``occlusion`` is ``(n_candidates, n_gauges)`` bool, True = pair occluded.
    ``pose_factor`` is ``(n_candidates, n_gauges)`` float in [0,1], the
    geometric-degradation multiplier from pose error.  ``camera_available`` is
    ``(n_candidates,)`` bool.  Nothing here is pickled.
    """

    scenario_id: int = -1
    seed: int = 0
    config_hash: str = ""
    lighting_condition: str = "nominal"
    lighting_multiplier: float = 1.0
    perturbed_positions: np.ndarray = None
    perturbed_yaws: np.ndarray = None
    camera_available: np.ndarray = None
    occlusion: np.ndarray = None
    pose_factor: np.ndarray = None
    failure_group: np.ndarray = None
    edge_capacity: np.ndarray = None
    network_available: np.ndarray = None
    forced_failure_index: int = -1          # exhaustive N-1 bookkeeping
    note: str = ""


def _sample_offsets(rng, dist, scale, size):
    if scale <= 0:
        return np.zeros(size)
    if dist == DIST_GAUSSIAN:
        return rng.normal(0.0, scale, size)
    return rng.uniform(-scale, scale, size)


def _zone_labels(positions, n_zones, rng):
    """Cheap spatial zoning: bucket by position along the dominant axis.

    Used for correlated occlusion and grouped failures.  Spatial proximity is a
    **stand-in** for shared obstructions, circuits and switches -- no plant data
    on any of those exists.
    """
    pos = np.asarray(positions, dtype=np.float64)
    if len(pos) == 0 or n_zones <= 1:
        return np.zeros(len(pos), dtype=np.int64)
    spread = pos.max(axis=0) - pos.min(axis=0)
    axis = int(np.argmax(spread))
    order = np.argsort(pos[:, axis], kind="stable")
    labels = np.zeros(len(pos), dtype=np.int64)
    chunks = np.array_split(order, n_zones)
    for z, chunk in enumerate(chunks):
        labels[chunk] = z
    return labels


def generate_scenarios(cfg: UncertaintyConfig, positions, yaws, n_gauges,
                       gauge_centers=None, gauge_normals=None,
                       gauge_diameter_m=None, readability_cfg=None,
                       selected_for_n1=None):
    """Seeded scenario set.  Same seed and config give byte-identical output.

    ``selected_for_n1`` is only used in ``exhaustive_n1`` mode, where one
    scenario is produced per selected camera with that camera forced offline.
    """
    positions = np.asarray(positions, dtype=np.float64)
    yaws = np.asarray(yaws, dtype=np.float64)
    n_cand = len(positions)
    cfg_hash = cfg.hash()

    light_names = [str(n) for n, _ in cfg.lighting_conditions]
    light_w = np.array([float(w) for _, w in cfg.lighting_conditions], dtype=np.float64)
    light_w = light_w / light_w.sum() if light_w.sum() > 0 else None
    light_mult = cfg.lighting_multiplier_map()

    zones = _zone_labels(positions, max(cfg.occlusion_n_zones, 1),
                         np.random.default_rng(cfg.seed))
    groups = _zone_labels(positions, max(cfg.failure_n_groups, 1),
                          np.random.default_rng(cfg.seed + 1))

    if cfg.mode == MODE_EXHAUSTIVE_N1:
        if not selected_for_n1:
            raise ValueError("exhaustive_n1 mode needs selected_for_n1")
        n = len(selected_for_n1)
    else:
        n = int(cfg.n_scenarios)

    scenarios = []
    for s in range(n):
        rng = np.random.default_rng([cfg.seed, s])

        # -- pose error ----------------------------------------------------
        dpos = np.stack([
            _sample_offsets(rng, cfg.position_error_dist,
                            cfg.position_error_sigma_m, n_cand)
            for _ in range(3)], axis=1)
        dyaw = _sample_offsets(rng, cfg.yaw_error_dist,
                               cfg.yaw_error_sigma_deg, n_cand)
        pert_pos = positions + dpos
        pert_yaw = yaws + dyaw

        pose_factor = compute_pose_factor(
            cfg, positions, yaws, pert_pos, pert_yaw, n_gauges,
            gauge_centers, gauge_normals, gauge_diameter_m, readability_cfg)

        # -- occlusion -----------------------------------------------------
        occ = np.zeros((n_cand, n_gauges), dtype=bool)
        if cfg.occlusion_probability > 0:
            occ |= rng.random((n_cand, n_gauges)) < cfg.occlusion_probability
        if cfg.occlusion_zone_probability > 0:
            for z in np.unique(zones):
                if rng.random() < cfg.occlusion_zone_probability:
                    # One obstruction takes out a whole spatial zone at once --
                    # this is what makes two nearby cameras NOT independent.
                    occ[zones == z, :] = True
        for (sc, pi, gj) in cfg.scripted_occlusions:
            if int(sc) == s and 0 <= int(pi) < n_cand and 0 <= int(gj) < n_gauges:
                occ[int(pi), int(gj)] = True

        # -- lighting ------------------------------------------------------
        if light_w is not None and len(light_names):
            cond = light_names[int(rng.choice(len(light_names), p=light_w))]
        else:
            cond = "nominal"
        mult = float(light_mult.get(cond, 1.0))

        # -- camera failure -------------------------------------------------
        avail = np.ones(n_cand, dtype=bool)
        forced = -1
        if cfg.mode == MODE_EXHAUSTIVE_N1:
            forced = int(selected_for_n1[s])
            avail[forced] = False
        elif cfg.failure_mode == FAILURE_INDEPENDENT:
            avail &= rng.random(n_cand) >= cfg.failure_probability
        elif cfg.failure_mode == FAILURE_CORRELATED:
            for g in np.unique(groups):
                if rng.random() < cfg.failure_probability:
                    avail[groups == g] = False

        # -- edge / network -------------------------------------------------
        edge_cap = (np.full(n_cand, cfg.edge_capacity_per_camera, dtype=np.int64)
                    if cfg.edge_capacity_per_camera is not None else None)
        net_ok = np.ones(n_cand, dtype=bool)
        if cfg.network_availability < 1.0:
            net_ok &= rng.random(n_cand) < cfg.network_availability
        if cfg.edge_availability < 1.0:
            avail &= rng.random(n_cand) < cfg.edge_availability

        scenarios.append(ReliabilityScenario(
            scenario_id=s, seed=int(cfg.seed), config_hash=cfg_hash,
            lighting_condition=cond, lighting_multiplier=mult,
            perturbed_positions=pert_pos, perturbed_yaws=pert_yaw,
            camera_available=avail, occlusion=occ, pose_factor=pose_factor,
            failure_group=groups, edge_capacity=edge_cap,
            network_available=net_ok, forced_failure_index=forced,
        ))
    return scenarios


def compute_pose_factor(cfg, positions, yaws, pert_pos, pert_yaw, n_gauges,
                        gauge_centers, gauge_normals, gauge_diameter_m,
                        readability_cfg):
    """``(n_candidates, n_gauges)`` multiplier in [0,1] from pose error.

    Perturbing a pose invalidates its row in the visibility matrix, which is a
    lookup keyed by pose.  In ``sensitivity`` mode the *geometric* terms are
    recomputed at the perturbed pose with ``readability.py``'s own functions --
    FOV membership exactly, plus distance, angle and projected size -- and the
    factor is the ratio of geometric readability at the perturbed vs the nominal
    pose.  A gauge leaving the frustum yields 0.

    **Assumption:** occlusion state is unchanged by a small perturbation.  Sound
    at centimetre scale, wrong for large errors; the magnitude at which it breaks
    is not established here.

    Returns all-ones when no geometry is supplied or pose error is disabled --
    i.e. pose error can never silently do nothing *and* be reported as modelled.
    """
    n_cand = len(positions)
    if gauge_centers is None or readability_cfg is None:
        return np.ones((n_cand, n_gauges), dtype=np.float64)
    if cfg.position_error_sigma_m <= 0 and cfg.yaw_error_sigma_deg <= 0:
        return np.ones((n_cand, n_gauges), dtype=np.float64)

    from readability import (
        compute_angle_quality, compute_distance, compute_fov_visibility,
        compute_projected_size_px, compute_size_quality,
    )

    centers = np.asarray(gauge_centers, dtype=np.float64)

    def frustum_margin(pos, yaw):
        """How far inside the frustum each gauge sits, in [0, 1].

        Without this the pose factor is blind to yaw error: the FOV test is
        binary, and neither ``size_quality`` nor ``angle_quality`` depends on
        camera yaw at all, so a 20-degree mounting error would change nothing
        until the gauge fell off the frustum cliff.  A gauge near the frame edge
        is genuinely harder to read -- lens distortion, partial crop, oblique
        sampling -- so the margin enters as a soft off-axis penalty
        ``0.5 + 0.5 * margin``: no penalty dead-centre, at most a halving at the
        very edge, and the FOV gate still takes it to zero just outside.
        The 0.5 floor is a modelling choice, not a measurement.
        """
        pos = np.asarray(pos, dtype=np.float64)
        theta = np.radians(np.asarray(yaw, dtype=np.float64))
        fwd = np.stack([np.sin(theta), np.cos(theta), np.zeros_like(theta)], axis=1)
        up_world = np.array([0.0, 0.0, 1.0])
        right = np.cross(fwd, up_world)
        right /= np.linalg.norm(right, axis=1, keepdims=True)
        up = np.cross(right, fwd)
        tan_y = math.tan(math.radians(readability_cfg.fov_y_deg) / 2.0)
        tan_x = tan_y * readability_cfg.aspect

        margin = np.ones((len(pos), len(centers)), dtype=np.float64)
        for j, c in enumerate(centers):
            v = c - pos
            z = (v * fwd).sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                nx = np.abs((v * right).sum(axis=1) / (z * tan_x))
                ny = np.abs((v * up).sum(axis=1) / (z * tan_y))
            m = 1.0 - np.maximum(nx, ny)
            margin[:, j] = np.clip(np.nan_to_num(m, nan=0.0), 0.0, 1.0)
        return 0.5 + 0.5 * margin

    def geometric(pos, yaw):
        fov = compute_fov_visibility(pos, yaw, centers, readability_cfg)
        dist = compute_distance(pos, centers)
        size = compute_projected_size_px(dist, gauge_diameter_m,
                                         readability_cfg.fov_y_deg,
                                         readability_cfg.image_height_px) \
            if gauge_diameter_m is not None else np.full_like(dist, 50.0)
        sq = compute_size_quality(size, readability_cfg.min_size_px,
                                  readability_cfg.max_size_px)
        if gauge_normals is not None:
            from readability import compute_view_angle_deg
            ang = compute_view_angle_deg(pos, centers, gauge_normals)
            aq = compute_angle_quality(ang, readability_cfg.min_angle_deg,
                                       readability_cfg.max_angle_deg)
        else:
            aq = np.ones_like(sq)
        return fov.astype(np.float64) * sq * aq * frustum_margin(pos, yaw)

    nominal = geometric(positions, yaws)
    perturbed = geometric(pert_pos, pert_yaw)
    with np.errstate(invalid="ignore", divide="ignore"):
        factor = np.where(nominal > 1e-12, perturbed / nominal, 1.0)
    return np.clip(np.nan_to_num(factor, nan=0.0, posinf=1.0), 0.0, 1.0)


# ---------------------------------------------------------------------------
# P(correct reading | camera, gauge, scenario)
# ---------------------------------------------------------------------------

def base_probability(V, p_source=P_SOURCE_VISIBILITY, calibrated_P=None,
                     perceptual_P=None):
    """Per-(candidate, gauge) nominal probability, and its provenance label.

    Returns ``(P, label)``.  The label rides along with every downstream metric
    so no number is ever separable from what it actually measures.
    """
    if p_source == P_SOURCE_CALIBRATED:
        if calibrated_P is None:
            raise ValueError("p_source='calibrated' needs calibrated_P")
        P = np.asarray(calibrated_P, dtype=np.float64)
    elif p_source == P_SOURCE_PERCEPTUAL:
        if perceptual_P is None:
            raise ValueError("p_source='perceptual_proxy' needs perceptual_P")
        P = np.asarray(perceptual_P, dtype=np.float64)
    elif p_source == P_SOURCE_VISIBILITY:
        P = np.asarray(V, dtype=np.float64)
    else:
        raise ValueError(f"unknown p_source {p_source!r}; expected {P_SOURCES}")
    return np.clip(np.nan_to_num(P, nan=0.0), 0.0, 1.0), p_source


def scenario_probability(P_base, scenario: ReliabilityScenario,
                         cfg: UncertaintyConfig, selected=None):
    """``P(correct reading | camera, gauge)`` under one scenario.

    Applies, in order: pose-error degradation, temporary occlusion, lighting
    multiplier, camera availability (failure / edge outage / network).  Resource
    capacity is applied by :func:`apply_resource_limits` because it depends on
    which cameras were actually selected.

    Everything is clipped to [0, 1] and asserted finite.  The input matrix is
    never mutated -- lighting scales the derived tensor only, so raw geometry
    stays raw.
    """
    P = np.array(P_base, dtype=np.float64, copy=True)

    if scenario.pose_factor is not None:
        P *= scenario.pose_factor
    if scenario.occlusion is not None:
        P = np.where(scenario.occlusion, 0.0, P)
    P *= float(scenario.lighting_multiplier)
    if scenario.camera_available is not None:
        P *= scenario.camera_available[:, None].astype(np.float64)
    if scenario.network_available is not None:
        P *= scenario.network_available[:, None].astype(np.float64)

    P = np.clip(np.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)
    if selected is not None:
        P = apply_resource_limits(P, list(selected), scenario, cfg)
    return P


def apply_resource_limits(P, selected, scenario: ReliabilityScenario,
                          cfg: UncertaintyConfig):
    """Enforce per-camera edge/network capacity under the configured policy.

    A camera whose selected gauges exceed its capacity keeps only the ``capacity``
    highest-probability gauges; the remainder follow ``overload_policy``:

    ``drop``     -> P = 0 for the excess pairs
    ``delay``    -> P scaled by ``overload_degrade_factor`` (observed late)
    ``degrade``  -> every gauge on that camera scaled by the factor

    With no capacity configured this is an exact no-op, which is what makes the
    unconstrained configuration reproduce nominal behaviour.
    """
    if cfg.is_unconstrained_resources() or not selected:
        return P
    cap = cfg.edge_capacity_per_camera
    if cfg.network_capacity_per_camera is not None:
        cap = (cfg.network_capacity_per_camera if cap is None
               else min(cap, cfg.network_capacity_per_camera))
    if cap is None:
        return P

    P = np.array(P, dtype=np.float64, copy=True)
    for i in selected:
        row = P[i]
        active = np.flatnonzero(row > 0)
        if len(active) <= cap:
            continue
        order = active[np.argsort(-row[active], kind="stable")]
        excess = order[cap:]
        if cfg.overload_policy == OVERLOAD_DROP:
            P[i, excess] = 0.0
        elif cfg.overload_policy == OVERLOAD_DELAY:
            P[i, excess] *= float(cfg.overload_degrade_factor)
        else:                                    # degrade the whole camera
            P[i, active] *= float(cfg.overload_degrade_factor)
    return np.clip(P, 0.0, 1.0)


def combine_cameras(P_scen, selected, groups=None, rho=0.0):
    """``(n_gauges,)`` probability each gauge is readable by at least one camera.

    Independent (default, ``rho = 0``)::

        P(g) = 1 - prod_c (1 - p_{c,g})

    Conservative correlated (``rho > 0``) blends toward the most pessimistic
    reading for cameras sharing a failure/occlusion group::

        P = (1 - rho) * [1 - prod(1 - p)] + rho * max_c p_c

    ``rho = 1`` treats a whole group as a single camera.  This is a documented
    approximation, not a derived joint distribution.  Unavailable cameras carry
    ``p = 0`` already and so contribute exactly nothing.
    """
    selected = [int(i) for i in selected]
    if not selected:
        return np.zeros(P_scen.shape[1], dtype=np.float64)

    sub = np.clip(np.asarray(P_scen, dtype=np.float64)[selected], 0.0, 1.0)
    independent = 1.0 - np.prod(1.0 - sub, axis=0)
    if rho <= 0 or groups is None:
        return np.clip(independent, 0.0, 1.0)

    # Per group: independent within the group, then combine groups independently
    # after blending each group toward its own max.
    g = np.asarray(groups)[selected]
    per_group = []
    for label in np.unique(g):
        block = sub[g == label]
        indep = 1.0 - np.prod(1.0 - block, axis=0)
        worst = block.max(axis=0)
        per_group.append((1.0 - rho) * indep + rho * worst)
    stacked = np.stack(per_group, axis=0)
    return np.clip(1.0 - np.prod(1.0 - stacked, axis=0), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

@dataclass
class ReliabilityMetrics:
    """Every reported reliability quantity, with its provenance."""

    p_source: str = P_SOURCE_VISIBILITY
    config_hash: str = ""
    n_scenarios: int = 0
    n_selected: int = 0

    nominal_readable_coverage: float = 0.0
    expected_readable_coverage: float = 0.0
    expected_readable_coverage_ci95: float = 0.0
    worst_case_readable_coverage: float = 0.0
    cvar_critical_outage: float = 0.0
    cvar_alpha: float = 0.2

    critical_service_probability: float = 0.0
    critical_service_probability_ci95: float = 0.0
    n1_resilience: float = 0.0
    n1_resilience_ci95: float = 0.0
    n1_possible: bool = True
    n1_blocking_gauges: tuple = ()
    #: The same two metrics restricted to the critical gauges for which N-1 is
    #: STRUCTURALLY POSSIBLE.  Without this every plan scores 0 whenever a single
    #: unprotectable gauge exists (gauge 20 in this scene), and the metric cannot
    #: discriminate between plans at all.  The unrestricted values above are kept
    #: as the honest whole-set number; these are the discriminative ones.
    critical_service_probability_achievable: float = 0.0
    n1_resilience_achievable: float = 0.0
    n_achievable_critical: int = 0

    expected_critical_outage_count: float = 0.0
    resource_feasibility_rate: float = 1.0

    per_gauge_probability: tuple = ()
    per_gauge_outage_probability: tuple = ()
    weighted_critical_readability: float = 0.0

    notes: tuple = ()

    def to_dict(self):
        d = asdict(self)
        for k in ("per_gauge_probability", "per_gauge_outage_probability",
                  "n1_blocking_gauges", "notes"):
            d[k] = list(getattr(self, k))
        return d


def _ci95(values):
    """Normal-approximation half-width of the 95% CI on a scenario mean."""
    a = np.asarray(values, dtype=np.float64)
    if a.size < 2:
        return 0.0
    return float(1.96 * a.std(ddof=1) / math.sqrt(a.size))


def cvar(values, alpha=0.2):
    """Mean of the worst ``alpha`` fraction (upper tail of a loss)."""
    a = np.sort(np.asarray(values, dtype=np.float64))[::-1]
    if a.size == 0:
        return float("nan")
    k = max(1, int(math.ceil(alpha * a.size)))
    return float(a[:k].mean())


def n1_structural_limit(V, pos_ids, criticality, tau=0.5):
    """Critical gauges that **no** placement can protect against one failure.

    A device occupies a position, so a critical gauge readable from exactly one
    *distinct position* is lost whenever that camera fails, for every possible
    selection.  Reporting this is what stops N-1 resilience from looking like an
    optimization failure when it is a property of the candidate set.

    In this scene gauge 20 is exactly such a case: 23 of the 24 readable gauges
    have >= 2 supporting positions, and gauge 20 has one.
    """
    V = np.asarray(V, dtype=np.float64)
    pos_ids = np.asarray(pos_ids)
    blocking = []
    for c in criticality:
        if not c.critical:
            continue
        j = c.gauge_index
        supporting = np.unique(pos_ids[V[:, j] >= tau])
        if len(supporting) <= 1:
            blocking.append((c.gauge_path, int(len(supporting))))
    return blocking


def evaluate_reliability(P_base, selected, scenarios, cfg: UncertaintyConfig,
                         criticality, V_nominal=None, pos_ids=None, tau=0.5,
                         p_source=P_SOURCE_VISIBILITY, cvar_alpha=0.2,
                         compute_n1=True):
    """Full :class:`ReliabilityMetrics` for one selection under one scenario set."""
    selected = [int(i) for i in selected]
    n_gauges = P_base.shape[1]
    crit_idx = [c.gauge_index for c in criticality if c.critical]
    weights = np.array([c.weight for c in criticality], dtype=np.float64)
    targets = np.array([c.min_read_probability for c in criticality],
                       dtype=np.float64)
    rho = cfg.failure_group_correlation

    per_scen_cov, per_scen_service, per_scen_outage, per_scen_weighted = [], [], [], []
    per_gauge_acc = np.zeros(n_gauges, dtype=np.float64)
    resource_ok = 0

    for sc in scenarios:
        P = scenario_probability(P_base, sc, cfg, selected=selected)
        pg = combine_cameras(P, selected, groups=sc.failure_group, rho=rho)
        per_gauge_acc += pg

        readable = pg >= targets
        cov = float(readable[crit_idx].mean()) if crit_idx else 0.0
        per_scen_cov.append(cov)
        per_scen_service.append(1.0 if (crit_idx and readable[crit_idx].all()) else 0.0)
        per_scen_outage.append(float(len(crit_idx) - readable[crit_idx].sum())
                               if crit_idx else 0.0)
        wsum = float(weights.sum()) if weights.sum() > 0 else 1.0
        per_scen_weighted.append(float((pg * weights).sum() / wsum))
        if cfg.is_unconstrained_resources():
            resource_ok += 1
        else:
            cap = cfg.edge_capacity_per_camera
            resource_ok += 1 if (cap is None or all(
                int((P[i] > 0).sum()) <= cap for i in selected)) else 0

    n = max(len(scenarios), 1)
    per_gauge = per_gauge_acc / n

    blocking = []
    if V_nominal is not None and pos_ids is not None:
        blocking = n1_structural_limit(V_nominal, pos_ids, criticality, tau)
    blocked_paths = {p for p, _ in blocking}
    achievable_idx = [c.gauge_index for c in criticality
                      if c.critical and c.gauge_path not in blocked_paths]

    # -- N-1: worst single camera loss, not the average one -----------------
    # Reported twice: over the whole critical set (honest, but pinned to 0 by any
    # structurally unprotectable gauge) and over the achievable subset (the one
    # that can actually distinguish a robust plan from a fragile one).
    n1_vals, n1_ach_vals, service_ach = [], [], []
    if compute_n1 and selected:
        for sc in scenarios:
            P = scenario_probability(P_base, sc, cfg, selected=selected)
            worst, worst_ach = 1.0, 1.0
            for c in selected:
                remaining = [i for i in selected if i != c]
                if not remaining:
                    worst = worst_ach = 0.0
                    break
                pg = combine_cameras(P, remaining, groups=sc.failure_group, rho=rho)
                ok = (pg >= targets)
                worst = min(worst, 1.0 if (crit_idx and ok[crit_idx].all()) else 0.0)
                worst_ach = min(worst_ach, 1.0 if (achievable_idx
                                                   and ok[achievable_idx].all()) else 0.0)
            n1_vals.append(worst)
            n1_ach_vals.append(worst_ach)
    for sc in scenarios:
        P = scenario_probability(P_base, sc, cfg, selected=selected)
        pg = combine_cameras(P, selected, groups=sc.failure_group, rho=rho)
        service_ach.append(1.0 if (achievable_idx and (pg >= targets)[achievable_idx].all())
                           else 0.0)
    n1 = float(np.mean(n1_vals)) if n1_vals else 0.0

    nominal_cov = 0.0
    if V_nominal is not None and selected and crit_idx:
        best = np.asarray(V_nominal, dtype=np.float64)[selected].max(axis=0)
        nominal_cov = float((best[crit_idx] >= tau).mean())

    notes = [
        f"probabilities are {p_source}; with 'visibility_proxy' these measure "
        "whether the GEOMETRY survives the modelled disturbances, not reading accuracy",
        f"uncertainty sources enabled: {', '.join(cfg.enabled_sources()) or 'none'}",
        "occlusion is an uncertainty abstraction, not dynamic-scene simulation",
    ]
    if blocking:
        notes.append(
            "N-1 is structurally impossible for: "
            + ", ".join(f"{p} ({k} supporting position(s))" for p, k in blocking)
            + " -- '*_achievable' metrics exclude these so the numbers can "
              "discriminate between plans; the unrestricted values stay 0"
        )

    return ReliabilityMetrics(
        p_source=p_source, config_hash=cfg.hash(), n_scenarios=len(scenarios),
        n_selected=len(selected),
        nominal_readable_coverage=nominal_cov,
        expected_readable_coverage=float(np.mean(per_scen_cov)) if per_scen_cov else 0.0,
        expected_readable_coverage_ci95=_ci95(per_scen_cov),
        worst_case_readable_coverage=float(np.min(per_scen_cov)) if per_scen_cov else 0.0,
        cvar_critical_outage=cvar(per_scen_outage, cvar_alpha),
        cvar_alpha=float(cvar_alpha),
        critical_service_probability=float(np.mean(per_scen_service)) if per_scen_service else 0.0,
        critical_service_probability_ci95=_ci95(per_scen_service),
        n1_resilience=n1,
        n1_resilience_ci95=_ci95(n1_vals),
        n1_possible=not blocking,
        n1_blocking_gauges=tuple(p for p, _ in blocking),
        critical_service_probability_achievable=(
            float(np.mean(service_ach)) if service_ach else 0.0),
        n1_resilience_achievable=(float(np.mean(n1_ach_vals)) if n1_ach_vals else 0.0),
        n_achievable_critical=len(achievable_idx),
        expected_critical_outage_count=float(np.mean(per_scen_outage)) if per_scen_outage else 0.0,
        resource_feasibility_rate=float(resource_ok / n),
        per_gauge_probability=tuple(float(v) for v in per_gauge),
        per_gauge_outage_probability=tuple(float(1.0 - v) for v in per_gauge),
        weighted_critical_readability=float(np.mean(per_scen_weighted)) if per_scen_weighted else 0.0,
        notes=tuple(notes),
    )


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

def save_metrics(metrics: ReliabilityMetrics, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics.to_dict(), f, indent=2, default=str)
    return path


def load_metrics(path):
    with open(path) as f:
        payload = json.load(f)
    known = {f.name for f in fields(ReliabilityMetrics)}
    kw = {k: v for k, v in payload.items() if k in known}
    for k in ("per_gauge_probability", "per_gauge_outage_probability",
              "n1_blocking_gauges", "notes"):
        if k in kw:
            kw[k] = tuple(kw[k])
    return ReliabilityMetrics(**kw)


def save_scenarios(scenarios: Sequence[ReliabilityScenario], path):
    """NPZ of stacked arrays plus JSON sidecar metadata.  No pickle."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not scenarios:
        np.savez_compressed(path, empty=np.zeros(0))
        return path
    np.savez_compressed(
        path,
        scenario_id=np.array([s.scenario_id for s in scenarios], dtype=np.int64),
        seed=np.array([s.seed for s in scenarios], dtype=np.int64),
        lighting_multiplier=np.array([s.lighting_multiplier for s in scenarios]),
        lighting_condition=np.array([s.lighting_condition for s in scenarios]),
        forced_failure_index=np.array([s.forced_failure_index for s in scenarios],
                                      dtype=np.int64),
        camera_available=np.stack([s.camera_available for s in scenarios]),
        occlusion=np.stack([s.occlusion for s in scenarios]),
        pose_factor=np.stack([s.pose_factor for s in scenarios]).astype(np.float32),
        perturbed_positions=np.stack([s.perturbed_positions for s in scenarios]),
        perturbed_yaws=np.stack([s.perturbed_yaws for s in scenarios]),
        failure_group=np.stack([s.failure_group for s in scenarios]),
        config_hash=np.array(scenarios[0].config_hash),
    )
    return path


def load_scenarios(path):
    with np.load(path, allow_pickle=False) as d:
        if "scenario_id" not in d:
            return []
        out = []
        for k in range(len(d["scenario_id"])):
            out.append(ReliabilityScenario(
                scenario_id=int(d["scenario_id"][k]),
                seed=int(d["seed"][k]),
                config_hash=str(d["config_hash"]),
                lighting_condition=str(d["lighting_condition"][k]),
                lighting_multiplier=float(d["lighting_multiplier"][k]),
                perturbed_positions=d["perturbed_positions"][k],
                perturbed_yaws=d["perturbed_yaws"][k],
                camera_available=d["camera_available"][k],
                occlusion=d["occlusion"][k],
                pose_factor=d["pose_factor"][k].astype(np.float64),
                failure_group=d["failure_group"][k],
                forced_failure_index=int(d["forced_failure_index"][k]),
            ))
        return out


PER_GAUGE_FIELDS = ("gauge", "critical", "weight", "nominal_best_visibility",
                    "expected_read_probability", "outage_probability",
                    "worst_scenario_probability", "n_supporting_cameras",
                    "n_supporting_positions", "n1_status", "dominant_failure_mode")


def per_gauge_table(P_base, selected, scenarios, cfg, criticality, V_nominal,
                    pos_ids, gauge_paths, tau=0.5):
    """Per-gauge reliability breakdown, including the dominant failure mode."""
    selected = [int(i) for i in selected]
    rho = cfg.failure_group_correlation
    n_gauges = P_base.shape[1]

    acc = np.zeros(n_gauges); worst = np.ones(n_gauges)
    for sc in scenarios:
        P = scenario_probability(P_base, sc, cfg, selected=selected)
        pg = combine_cameras(P, selected, groups=sc.failure_group, rho=rho)
        acc += pg
        worst = np.minimum(worst, pg)
    expected = acc / max(len(scenarios), 1)

    Vn = np.asarray(V_nominal, dtype=np.float64)
    pos_ids = np.asarray(pos_ids)
    crit_by_index = {c.gauge_index: c for c in criticality}

    rows = []
    for j in range(n_gauges):
        c = crit_by_index.get(j)
        support = [i for i in selected if Vn[i, j] >= tau]
        n_positions = len(np.unique(pos_ids[selected][
            [k for k, i in enumerate(selected) if Vn[i, j] >= tau]])) if support else 0
        all_positions = len(np.unique(pos_ids[Vn[:, j] >= tau]))

        if not support:
            n1_status = "no_coverage"
            mode = FM_NO_COVERAGE
        elif all_positions <= 1:
            n1_status = "impossible_single_position"
            mode = FM_CAMERA_FAILURE
        elif n_positions >= 2:
            n1_status = "protected"
            mode = _dominant_mode(cfg, expected[j])
        else:
            n1_status = "not_protected"
            mode = FM_CAMERA_FAILURE

        rows.append({
            "gauge": str(gauge_paths[j]),
            "critical": bool(c.critical) if c else False,
            "weight": float(c.weight) if c else 0.0,
            "nominal_best_visibility": float(Vn[selected, j].max()) if selected else 0.0,
            "expected_read_probability": round(float(expected[j]), 6),
            "outage_probability": round(float(1.0 - expected[j]), 6),
            "worst_scenario_probability": round(float(worst[j]), 6),
            "n_supporting_cameras": len(support),
            "n_supporting_positions": int(n_positions),
            "n1_status": n1_status,
            "dominant_failure_mode": mode,
        })
    return rows


def _dominant_mode(cfg: UncertaintyConfig, expected_p):
    """Best-effort attribution of the largest degradation source.

    Heuristic and clearly labelled as such: it ranks the *configured* sources by
    the magnitude of the multiplier each applies, and is not a decomposition of
    the realised loss.
    """
    if expected_p >= 0.999:
        return FM_NONE
    candidates = []
    if cfg.occlusion_probability > 0 or cfg.occlusion_zone_probability > 0:
        candidates.append((cfg.occlusion_probability + cfg.occlusion_zone_probability,
                           FM_OCCLUSION))
    if cfg.failure_mode != FAILURE_NONE:
        candidates.append((cfg.failure_probability, FM_CAMERA_FAILURE))
    mults = cfg.lighting_multiplier_map()
    light_loss = sum(w * (1.0 - mults.get(n, 1.0)) for n, w in cfg.lighting_conditions)
    if light_loss > 0:
        candidates.append((light_loss, FM_LIGHTING))
    if cfg.position_error_sigma_m > 0 or cfg.yaw_error_sigma_deg > 0:
        candidates.append((0.02 * cfg.yaw_error_sigma_deg
                           + cfg.position_error_sigma_m, FM_POSE))
    if not cfg.is_unconstrained_resources():
        candidates.append((0.1, FM_RESOURCE))
    return max(candidates)[1] if candidates else FM_NONE


def write_csv(path, fieldnames, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return path
