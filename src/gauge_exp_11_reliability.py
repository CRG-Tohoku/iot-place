"""Reliability-aware placement: nominal vs robust plans under uncertainty.

Objective: test whether selecting for the
probability that critical gauges stay readable under uncertainty beats selecting
for nominal geometric coverage.

    A reliability-aware placement can maximize the probability that critical
    gauges remain correctly readable under operational uncertainty and camera
    failures, rather than merely maximizing nominal geometric coverage.

Runs entirely in a plain interpreter on exported matrices -- no Isaac Sim, no
GPU.  Existing artifacts are never overwritten without ``--overwrite``.

**What the numbers mean.**  With the default ``--p-source visibility`` every
probability is the probability that the *geometry* survives the modelled
disturbances, not a validated reading probability.  WP-1's calibrated model
discriminates a proxy reader label, not real gauge readings, and its held-out
AUROC is run-dependent -- it has measured below chance (0.457) and above it
(0.632); check the calibration run's ``calibration_metrics.json`` for the
number in force before trusting ``--p-source calibrated``.  It is available via
that flag but is not the default.  (In this repository only ``shortlist`` is
used, by ``experiments/common/rev_common.py``.)

Four quantities are reported separately throughout, because a plan can be
excellent on the first and poor on the rest:
nominal readability / expected reliability / N-1 resilience / tail risk.

Usage::

    python3 gauge_exp_11_reliability.py \\
        --visibility-export data/cs_v1/visibility_export.npz \\
        --geometry  data/geometry/gauge_geometry_with_yaw.npz \\
        --n-scenarios 200 --seed 0 --k 5 10 --out-dir <RUN>/reliability
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np

from reliability import (
    FAILURE_CORRELATED,
    FAILURE_INDEPENDENT,
    FAILURE_NONE,
    P_SOURCE_CALIBRATED,
    P_SOURCE_PERCEPTUAL,
    P_SOURCE_VISIBILITY,
    P_SOURCES,
    UncertaintyConfig,
    base_probability,
    default_criticality,
    evaluate_reliability,
    generate_scenarios,
    load_criticality,
    n1_structural_limit,
    per_gauge_table,
    save_criticality,
    save_metrics,
    save_scenarios,
    write_csv,
    PER_GAUGE_FIELDS,
)
from reliability_selection import (
    ReliabilityContext,
    build_scenario_tensor,
    select_nominal_greedy,
    select_random_feasible,
    select_reliability_greedy,
    select_two_stage,
)

import paths  # noqa: E402  repository-relative data locations

DEFAULT_CACHE = str(paths.DATA)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--visibility-export",
                   default=str(paths.CS_V1))
    p.add_argument("--geometry",
                   default=str(paths.GEO_YAW))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--overwrite", action="store_true")

    p.add_argument("--p-source", default=P_SOURCE_VISIBILITY, choices=P_SOURCES)
    p.add_argument("--calibrated-matrix", default=None,
                   help="calibrated_readability_matrix.npz for --p-source calibrated")
    p.add_argument("--criticality", default=None, help="criticality JSON")

    p.add_argument("--k", type=int, nargs="+", default=[5, 10])
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--n-scenarios", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cvar-alpha", type=float, default=0.2)

    p.add_argument("--pose-sigma-m", type=float, default=0.02)
    p.add_argument("--yaw-sigma-deg", type=float, default=2.0)
    p.add_argument("--occlusion-prob", type=float, default=0.05)
    p.add_argument("--occlusion-zone-prob", type=float, default=0.05)
    p.add_argument("--failure-prob", type=float, default=0.02)
    p.add_argument("--rho", type=float, default=0.0)
    p.add_argument("--edge-capacity", type=int, default=None)

    p.add_argument("--w-expected", type=float, default=1.0)
    p.add_argument("--w-service", type=float, default=1.0)
    p.add_argument("--w-n1", type=float, default=1.0)
    p.add_argument("--w-risk", type=float, default=0.25)

    p.add_argument("--max-candidates", type=int, default=2500,
                   help="cap on the candidate shortlist (poses that read >=1 gauge)")
    p.add_argument("--ablations", action="store_true")
    p.add_argument("--sensitivity", action="store_true")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------

def build_config(args, **overrides):
    kw = dict(
        position_error_sigma_m=args.pose_sigma_m,
        yaw_error_sigma_deg=args.yaw_sigma_deg,
        occlusion_probability=args.occlusion_prob,
        occlusion_zone_probability=args.occlusion_zone_prob,
        failure_mode=FAILURE_INDEPENDENT if args.failure_prob > 0 else FAILURE_NONE,
        failure_probability=args.failure_prob,
        failure_group_correlation=args.rho,
        edge_capacity_per_camera=args.edge_capacity,
        seed=args.seed, n_scenarios=args.n_scenarios,
    )
    kw.update(overrides)
    return UncertaintyConfig(**kw)


def load_scene(args):
    from iot_selection_data import load_gauge_geometry_full, load_visibility_export
    from readability import (ReadabilityConfig, gauge_diameter_from_extents,
                             gauge_normals_from_yaw)

    export = load_visibility_export(cache_path=args.visibility_export)
    geo = load_gauge_geometry_full(args.geometry)
    if geo is None:
        raise SystemExit(f"no gauge geometry at {args.geometry}")
    paths = [str(p) for p in export.gauge_paths]
    index = {str(p): i for i, p in enumerate(geo["gauge_paths"])}
    order = np.array([index[p] for p in paths], dtype=np.int64)
    return {
        "export": export, "gauge_paths": paths,
        "centers": geo["centers"][order],
        "diameter": gauge_diameter_from_extents(geo["extents"][order]),
        "normals": gauge_normals_from_yaw(geo["gauge_yaw_deg"][order]),
        "rcfg": ReadabilityConfig(),
    }


def shortlist(V, tau, cap):
    """Poses that read at least one gauge; the rest cannot contribute anything.

    Dropping them is lossless for coverage and is what makes Monte Carlo over the
    candidate set tractable (2,130 of 37,976 poses on this scene).  The drop is
    reported in the metadata rather than done silently.
    """
    useful = np.flatnonzero((V >= tau).any(axis=1))
    if len(useful) > cap:
        # Keep the highest-coverage poses; a cap this high is not expected to
        # bind on this scene and is recorded when it does.
        order = np.argsort(-(V[useful] >= tau).sum(axis=1), kind="stable")
        useful = np.sort(useful[order[:cap]])
    return useful


def make_ctx(args, P_scen, export, idx, crit, costs=None, **kw):
    weights = np.array([c.weight for c in crit], dtype=np.float64)
    targets = np.array([c.min_read_probability for c in crit], dtype=np.float64)
    return ReliabilityContext(
        pos_ids=export.pos_ids[idx], positions=export.positions[idx],
        tau=args.tau, rng=np.random.default_rng(args.seed),
        P_scenarios=P_scen,
        critical_indices=tuple(c.gauge_index for c in crit if c.critical),
        weights_per_gauge=weights, targets_per_gauge=targets,
        costs=np.zeros(len(idx)) if costs is None else costs,
        w_expected=args.w_expected, w_service=args.w_service,
        w_n1=args.w_n1, w_risk=args.w_risk, cvar_alpha=args.cvar_alpha,
        rho=args.rho, p_source=args.p_source, **kw)


def export_support_matrices(P_base, selected, scenarios, cfg, crit, targets,
                            gauge_paths, path):
    """Scenario x gauge and removed-camera x gauge support matrices.

    Figure 8 of the paper package needs to show *which* gauges survive *which*
    scenario, and which survive the loss of each individual selected camera.
    The aggregate per-gauge table cannot answer either question, so the raw
    boolean matrices are exported here.

    ``supported[s, g]``      gauge g readable in scenario s by the selection
    ``n1_supported[c, g]``   gauge g readable in the median scenario after
                             removing selected camera c (worst-case over
                             scenarios is also recorded)
    """
    from reliability import combine_cameras, scenario_probability

    sel = [int(i) for i in selected]
    rho = cfg.failure_group_correlation
    n_g = P_base.shape[1]

    supported = np.zeros((len(scenarios), n_g), dtype=bool)
    for s, sc in enumerate(scenarios):
        P = scenario_probability(P_base, sc, cfg, selected=sel)
        supported[s] = combine_cameras(P, sel, groups=sc.failure_group,
                                       rho=rho) >= targets

    n1 = np.zeros((len(sel), n_g), dtype=bool)
    n1_worst = np.ones((len(sel), n_g), dtype=bool)
    for ci, c in enumerate(sel):
        remaining = [i for i in sel if i != c]
        per_scen = np.zeros((len(scenarios), n_g), dtype=bool)
        for s, sc in enumerate(scenarios):
            P = scenario_probability(P_base, sc, cfg, selected=remaining)
            per_scen[s] = (combine_cameras(P, remaining, groups=sc.failure_group,
                                           rho=rho) >= targets) if remaining else False
        n1[ci] = per_scen.mean(axis=0) >= 0.5      # supported in most scenarios
        n1_worst[ci] = per_scen.all(axis=0)        # supported in EVERY scenario

    np.savez_compressed(
        path, supported=supported, n1_supported=n1, n1_supported_worst=n1_worst,
        selected=np.array(sel, dtype=np.int64),
        gauge_paths=np.array([str(g) for g in gauge_paths]),
        critical=np.array([c.critical for c in crit], dtype=bool),
        targets=np.asarray(targets, dtype=np.float64))
    return path


def summarize(name, k, m):
    return {
        "method": name, "k": k, "n_devices": m.n_selected,
        "nominal_coverage": round(m.nominal_readable_coverage, 6),
        "expected_coverage": round(m.expected_readable_coverage, 6),
        "expected_coverage_ci95": round(m.expected_readable_coverage_ci95, 6),
        "worst_case_coverage": round(m.worst_case_readable_coverage, 6),
        "cvar_outage": round(m.cvar_critical_outage, 6),
        "critical_service_probability": round(m.critical_service_probability, 6),
        "service_ci95": round(m.critical_service_probability_ci95, 6),
        "n1_resilience": round(m.n1_resilience, 6),
        "n1_ci95": round(m.n1_resilience_ci95, 6),
        "service_achievable": round(m.critical_service_probability_achievable, 6),
        "n1_achievable": round(m.n1_resilience_achievable, 6),
        "n_achievable_critical": m.n_achievable_critical,
        "expected_outage_count": round(m.expected_critical_outage_count, 6),
        "p_source": m.p_source,
    }


def _print_row(r):
    print(f"  {r['method']:<20} k={r['k']:<3} n={r['n_devices']:<3} "
          f"nominal={r['nominal_coverage']:.3f} "
          f"expected={r['expected_coverage']:.3f}+-{r['expected_coverage_ci95']:.3f} "
          f"worst={r['worst_case_coverage']:.3f} "
          f"CVaR={r['cvar_outage']:.2f} "
          f"service*={r['service_achievable']:.3f} "
          f"N-1*={r['n1_achievable']:.3f}")


# ---------------------------------------------------------------------------

def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    sentinel = os.path.join(args.out_dir, "placement_comparison.csv")
    if os.path.exists(sentinel) and not args.overwrite:
        raise SystemExit(f"{args.out_dir} already holds results; pass --overwrite")

    scene = load_scene(args)
    export = scene["export"]
    V_full = np.asarray(export.V, dtype=np.float64)

    idx = shortlist(V_full, args.tau, args.max_candidates)
    V = V_full[idx]

    crit = (load_criticality(args.criticality) if args.criticality
            else default_criticality(scene["gauge_paths"], V_full, args.tau))
    crit_idx = [c.gauge_index for c in crit if c.critical]

    # -- P source ----------------------------------------------------------
    calibrated_P = perceptual_P = None
    if args.p_source == P_SOURCE_CALIBRATED:
        if not args.calibrated_matrix:
            raise SystemExit("--p-source calibrated needs --calibrated-matrix")
        from readability_calibration import load_calibrated_matrix
        cal = load_calibrated_matrix(args.calibrated_matrix)
        calibrated_P = np.asarray(cal.P, dtype=np.float64)[idx]
        print("WARNING: --p-source calibrated. The calibrated model "
              "discriminates a proxy reader label (proxy_needle_angle), not "
              "real gauge readings, and its held-out AUROC is run-dependent "
              "-- it has measured both below chance (0.457) and above it "
              "(0.632) across different calibration runs. Check the "
              "calibration_metrics.json for the run behind --calibrated-matrix "
              "before trusting it, and treat every number below as resting on "
              "a proxy label either way.")
    elif args.p_source == P_SOURCE_PERCEPTUAL:
        from readability import compute_readability_score
        perceptual_P = compute_readability_score(
            np.ones_like(V), (V > 0).astype(float), V, np.ones_like(V))
    P_base, p_label = base_probability(V, args.p_source, calibrated_P, perceptual_P)

    cfg = build_config(args)

    print("=" * 78)
    print("=== gauge_exp_11: reliability-aware placement under uncertainty ===")
    print("=" * 78)
    print(f"candidate poses      : {V_full.shape[0]} total -> {len(idx)} shortlisted "
          f"(poses reading >=1 gauge; the rest cannot contribute)")
    print(f"gauges               : {V_full.shape[1]} total, "
          f"{len(crit_idx)} critical (reachable), "
          f"{V_full.shape[1] - len(crit_idx)} out of scope (unreachable)")
    print(f"probability source   : {p_label}"
          + ("  [GEOMETRY survival, NOT validated reading accuracy]"
             if p_label == P_SOURCE_VISIBILITY else ""))
    print(f"uncertainty sources  : {', '.join(cfg.enabled_sources()) or 'none'}")
    print(f"scenarios            : {cfg.n_scenarios} (seed {cfg.seed}), "
          f"config {cfg.hash()}")

    blocking = n1_structural_limit(V_full, export.pos_ids, crit, args.tau)
    if blocking:
        print("\n*** STRUCTURAL N-1 LIMIT ***")
        for path, n in blocking:
            print(f"  {path.split('/')[-1]}: {n} supporting position(s) -- N-1 is "
                  "IMPOSSIBLE for this gauge under ANY placement")
        print(f"  => maximum achievable N-1 critical service is "
              f"{len(crit_idx) - len(blocking)}/{len(crit_idx)} gauges.")
        print("  Raising this ceiling needs NEW CANDIDATES (see WP-2 adaptive "
              "generation), not a better optimizer.")

    # -- scenarios ---------------------------------------------------------
    t0 = time.time()
    scenarios = generate_scenarios(
        cfg, export.positions[idx], export.yaws[idx], V.shape[1],
        scene["centers"], scene["normals"], scene["diameter"], scene["rcfg"])
    P_scen = build_scenario_tensor(P_base, scenarios, cfg)
    print(f"\nscenario tensor: {P_scen.shape} in {time.time() - t0:.1f}s")

    ctx = make_ctx(args, P_scen, export, idx, crit)

    # -- 1 & 2: equal camera count ----------------------------------------
    rows, selections = [], {}
    print("\n=== Equal camera count ===")
    print("  (service* and N-1* are computed over the critical gauges for which "
          "N-1 is STRUCTURALLY POSSIBLE;\n   the unrestricted values are in the CSV "
          "and are pinned to 0 by any unprotectable gauge)")
    for k in args.k:
        for name, sel in (
            ("NominalGreedy", select_nominal_greedy(ctx, V, k)),
            ("ReliabilityGreedy", select_reliability_greedy(ctx, k)),
            ("TwoStage", select_two_stage(ctx, V, k)),
            ("RandomFeasible", select_random_feasible(ctx, k)),
        ):
            m = evaluate_reliability(P_base, sel, scenarios, cfg, crit,
                                     V_nominal=V, pos_ids=export.pos_ids[idx],
                                     tau=args.tau, p_source=p_label,
                                     cvar_alpha=args.cvar_alpha)
            r = summarize(name, k, m)
            rows.append(r)
            selections[f"{name}_K{k}"] = [int(idx[i]) for i in sel]
            _print_row(r)
            if name == "ReliabilityGreedy":
                save_metrics(m, os.path.join(args.out_dir, f"metrics_{name}_K{k}.json"))

    write_csv(sentinel, list(rows[0].keys()), rows)

    # -- 6: per-gauge table -------------------------------------------------
    k_ref = args.k[-1]
    ref_sel = select_reliability_greedy(ctx, k_ref)
    table = per_gauge_table(P_base, ref_sel, scenarios, cfg, crit, V,
                            export.pos_ids[idx], scene["gauge_paths"], args.tau)
    write_csv(os.path.join(args.out_dir, "per_gauge_reliability.csv"),
              list(PER_GAUGE_FIELDS), table)
    print(f"\n=== Per-gauge reliability (ReliabilityGreedy, K={k_ref}) ===")
    print(f"  {'gauge':<11}{'crit':<6}{'E[read]':<9}{'outage':<9}{'worst':<8}"
          f"{'cams':<6}{'N-1 status':<28}mode")
    for r in table:
        if not r["critical"]:
            continue
        print(f"  {r['gauge'].split('/')[-1]:<11}{'yes':<6}"
              f"{r['expected_read_probability']:<9.3f}{r['outage_probability']:<9.3f}"
              f"{r['worst_scenario_probability']:<8.3f}{r['n_supporting_cameras']:<6}"
              f"{r['n1_status']:<28}{r['dominant_failure_mode']}")

    # -- 4: ablations -------------------------------------------------------
    ab_rows = []
    if args.ablations:
        print("\n=== Uncertainty ablations (K=%d) ===" % k_ref)
        ablations = {
            "none": dict(position_error_sigma_m=0, yaw_error_sigma_deg=0,
                         occlusion_probability=0, occlusion_zone_probability=0,
                         lighting_conditions=(("nominal", 1.0),),
                         failure_mode=FAILURE_NONE),
            "pose_only": dict(occlusion_probability=0, occlusion_zone_probability=0,
                              lighting_conditions=(("nominal", 1.0),),
                              failure_mode=FAILURE_NONE),
            "occlusion_only": dict(position_error_sigma_m=0, yaw_error_sigma_deg=0,
                                   lighting_conditions=(("nominal", 1.0),),
                                   failure_mode=FAILURE_NONE),
            "lighting_only": dict(position_error_sigma_m=0, yaw_error_sigma_deg=0,
                                  occlusion_probability=0,
                                  occlusion_zone_probability=0,
                                  failure_mode=FAILURE_NONE),
            "failure_only": dict(position_error_sigma_m=0, yaw_error_sigma_deg=0,
                                 occlusion_probability=0,
                                 occlusion_zone_probability=0,
                                 lighting_conditions=(("nominal", 1.0),),
                                 failure_mode=FAILURE_INDEPENDENT),
            "all_combined": {},
        }
        for label, over in ablations.items():
            c = build_config(args, **over)
            sc = generate_scenarios(c, export.positions[idx], export.yaws[idx],
                                    V.shape[1], scene["centers"], scene["normals"],
                                    scene["diameter"], scene["rcfg"])
            Ps = build_scenario_tensor(P_base, sc, c)
            cx = make_ctx(args, Ps, export, idx, crit)
            for method, sel in (("NominalGreedy", select_nominal_greedy(cx, V, k_ref)),
                                ("ReliabilityGreedy", select_reliability_greedy(cx, k_ref))):
                m = evaluate_reliability(P_base, sel, sc, c, crit, V_nominal=V,
                                         pos_ids=export.pos_ids[idx], tau=args.tau,
                                         p_source=p_label, cvar_alpha=args.cvar_alpha)
                row = summarize(method, k_ref, m)
                row["ablation"] = label
                row["sources_enabled"] = ",".join(c.enabled_sources()) or "none"
                ab_rows.append(row)
            a, b = ab_rows[-2], ab_rows[-1]
            print(f"  {label:<16} nominal-greedy expected={a['expected_coverage']:.3f} "
                  f"N-1*={a['n1_achievable']:.3f} | reliability expected="
                  f"{b['expected_coverage']:.3f} N-1*={b['n1_achievable']:.3f}")
        write_csv(os.path.join(args.out_dir, "ablations.csv"),
                  list(ab_rows[0].keys()), ab_rows)

    # -- 5: sensitivity -----------------------------------------------------
    sens_rows = []
    if args.sensitivity:
        print("\n=== Sensitivity sweeps (K=%d, ReliabilityGreedy) ===" % k_ref)
        sweeps = (
            [("yaw_sigma_deg", v, dict(yaw_error_sigma_deg=v)) for v in (0, 2, 5, 10)]
            + [("occlusion_prob", v, dict(occlusion_probability=v)) for v in (0, 0.05, 0.15, 0.3)]
            + [("failure_prob", v, dict(failure_mode=FAILURE_INDEPENDENT,
                                        failure_probability=v)) for v in (0, 0.02, 0.1, 0.25)]
            + [("lighting_severity", v, dict(lighting_severity=v)) for v in (1.0, 1.5, 2.0)]
            + [("n_scenarios", v, dict(n_scenarios=v)) for v in (50, 100, 200)]
            + [("seed", v, dict(seed=v)) for v in (0, 1, 2)]
        )
        for param, value, over in sweeps:
            c = build_config(args, **over)
            sc = generate_scenarios(c, export.positions[idx], export.yaws[idx],
                                    V.shape[1], scene["centers"], scene["normals"],
                                    scene["diameter"], scene["rcfg"])
            Ps = build_scenario_tensor(P_base, sc, c)
            cx = make_ctx(args, Ps, export, idx, crit)
            sel = select_reliability_greedy(cx, k_ref)
            m = evaluate_reliability(P_base, sel, sc, c, crit, V_nominal=V,
                                     pos_ids=export.pos_ids[idx], tau=args.tau,
                                     p_source=p_label, cvar_alpha=args.cvar_alpha)
            row = summarize("ReliabilityGreedy", k_ref, m)
            row["parameter"] = param
            row["value"] = value
            sens_rows.append(row)
            print(f"  {param:<18}={str(value):<6} expected={row['expected_coverage']:.3f} "
                  f"worst={row['worst_case_coverage']:.3f} "
                  f"CVaR={row['cvar_outage']:.2f} N-1*={row['n1_achievable']:.3f}")
        write_csv(os.path.join(args.out_dir, "sensitivity.csv"),
                  list(sens_rows[0].keys()), sens_rows)

    # -- artifacts ---------------------------------------------------------
    cfg.save(os.path.join(args.out_dir, "uncertainty_config.json"))
    save_criticality(crit, os.path.join(args.out_dir, "criticality.json"))
    save_scenarios(scenarios, os.path.join(args.out_dir, "scenarios.npz"))
    export_support_matrices(
        P_base, ref_sel, scenarios, cfg, crit,
        np.array([c.min_read_probability for c in crit], dtype=np.float64),
        scene["gauge_paths"],
        os.path.join(args.out_dir, "support_matrices.npz"))
    with open(os.path.join(args.out_dir, "selections.json"), "w") as f:
        json.dump({"selections": selections,
                   "shortlist_indices": [int(i) for i in idx]}, f, indent=2)
    with open(os.path.join(args.out_dir, "run_metadata.json"), "w") as f:
        json.dump({
            "p_source": p_label,
            "p_source_meaning": (
                "probability the GEOMETRY survives the modelled disturbances; "
                "NOT a validated reading probability"
                if p_label == P_SOURCE_VISIBILITY else
                "calibrated reading probability (see WP-1 AUROC caveat)"
                if p_label == P_SOURCE_CALIBRATED else
                "hand-tuned perceptual proxy, never validated against reading outcomes"),
            "config": cfg.to_dict(), "config_hash": cfg.hash(),
            "n_candidates_total": int(V_full.shape[0]),
            "n_candidates_shortlisted": int(len(idx)),
            "n_critical": len(crit_idx),
            "n1_structural_blocking": [list(b) for b in blocking],
            "max_achievable_n1_gauges": len(crit_idx) - len(blocking),
            "weights": {"expected": args.w_expected, "service": args.w_service,
                        "n1": args.w_n1, "risk": args.w_risk},
            "assumptions": [
                "uncertainty magnitudes are configuration, not plant measurements",
                "occlusion dropout is an uncertainty abstraction, not dynamic-scene simulation",
                "failure/occlusion correlation groups are synthesized from spatial proximity",
                "pose sensitivity assumes occlusion is unchanged by small perturbations",
                "resource limits are applied when scoring a selection, and approximated "
                "as absent while ranking candidates during greedy",
            ],
        }, f, indent=2, default=str)

    print(f"\nArtifacts in {args.out_dir}:")
    for n in ("placement_comparison.csv", "per_gauge_reliability.csv",
              "ablations.csv" if args.ablations else None,
              "sensitivity.csv" if args.sensitivity else None,
              "uncertainty_config.json", "criticality.json", "scenarios.npz",
              "selections.json", "run_metadata.json"):
        if n:
            print(f"  {n}")
    print("\nNOTE: nominal readability, expected reliability, N-1 resilience and "
          "tail risk are DIFFERENT quantities and are reported separately above. "
          f"All probabilities are {p_label}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
