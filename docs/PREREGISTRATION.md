> **Public copy.** This is a lightly edited copy of the preregistration used for the
> revision experiments. Internal team-member labels and reviewer-comment numbers were
> replaced by neutral wording and paths were updated to this repository's layout; the
> protocol, decisions, deviations and their timing are unchanged. Documents it cites
> under `reports/`, `EXPERIMENT_REGISTRY.md` and the risk register are internal working
> documents and are not part of this repository. Run IDs (EB.., N1-.., PX.., WP2-S005-csv3)
> map to `results/` (see README). sha256 of the frozen original: `82feb3ced7ddcefe24156e730188706558d13d64c083ae5b96773967ce1fa54e`.

# Preregistration: IoTJ major-revision experiments

Frozen 2026-11-28, before any multi-seed, held-out, sensitivity, N-1 or
refinement result was produced. The sha256 of this file is recorded in
`EXPERIMENT_REGISTRY.md`. Any later deviation is logged in §9 with its reason
and is never silent.

Code frozen with this protocol:

- `experiments/common/rev_common.py` (sha256 `9ce3f293…`)
- `experiments/common/baselines.py` (sha256 `0a9f043e…`)

## 0. What was seen before freezing

1. `test_reproduce_submitted.py` reproduces every row of the submitted
   `placement_comparison.csv` to 1e-6 (seed 0, 100 in-sample scenarios,
   as-submitted model). This is a correctness check, not a result.
2. A normal-convention diagnostic. The yaw-derived gauge normals agree in sign
   with the mesh-derived dial normals for 12 of 30 gauges, and for 9 of the 24
   critical gauges. Under the as-submitted model, 56.4% of readable pairs are
   immune to pose error in all 100 scenarios. Under the corrected model the
   figure is 8.3%.
3. **One smoke replication.** Selection seed 1000, evaluation seed 2000, 1,000
   evaluation scenarios, corrected model, K = 9 and 15, all methods
   (`experiments/common/smoke/smoke_r0_corrected.log`). The method definitions
   and λ below were fixed in code before this run and are not changed because
   of it. It is disclosed because it was seen.

## 1. Candidate sets (never blended)

- **CS-v1.** The submitted shortlist: 2,130 poses of `visibility_export.npz`
  (sha256 prefix in each run stamp), 24 critical gauges at τ = 0.5.
- **CS-v2.** The corrected re-export from WP4:
  - D4 orientation mask fixed;
  - candidate points on gauge assemblies excluded;
  - seeded sampling;
  - the same ray rules (`util.is_gauge_readable_ray`, first hit on `mesh_Display` or `mesh_Pointer`);
  - the same height policy as CS-v1, unless WP4 documents a change before export.

  CS-v2 becomes the primary candidate set only after it passes the independent
  WP4 audit. Until then CS-v1 is primary. Both are always reported.
- **Refinement variants** (denser, finer yaw, pitch, local grids) are WP4
  evidence about the single-view ceiling. They are not primary placement
  datasets.

## 2. Scenario models

- **as_submitted.** Exactly gauge_exp_11. Gauge normals come from the yaw
  convention.
- **corrected (primary).** Dial normals come from the mesh
  (`gauge_geometry_with_normals.npz`). Everything else is identical, including:
  - the `nominal geometric = 0 → factor 1` rule (`reliability.py:563`), which
    is kept, because forcing those pairs to 0 would contradict the PhysX ray
    test that found them visible;
  - the residual immune fraction (8.3% on CS-v1), which is reported.
- **Combination.** Visibility fractions are combined by noisy-OR and
  thresholded at 0.5. This is the submitted definition and is kept for
  comparability. Its effect (pairs readable only through combination) is
  reported as an audit quantity, not changed.

## 3. Replication, seeds, CIs

- **Replication.** 10 replications, r = 0…9. Selection scenarios use
  `UncertaintyConfig(seed = 1000 + r, n_scenarios = 100)`. Held-out evaluation
  scenarios use `seed = 2000 + r, n_scenarios = 1000`. Within a scenario set,
  scenario s uses `default_rng([seed, s])`.
- **What each method sees.** Every method is selected on its replication's
  selection set and evaluated on that replication's evaluation set. All methods
  share the same evaluation scenarios, so comparisons are paired.
- **Replication unit = replication r.** CIs are two-sided 95% t-intervals over
  the 10 per-replication values, or over paired per-replication differences.
  Gauges and scenarios are never treated as independent replications.
  Within-replication scenario bootstrap intervals may be shown as a secondary
  quantity, labelled as such.
- **Classification.** A difference is `better`/`worse` only if its paired CI
  excludes 0, otherwise `inconclusive`, respecting metric direction
  (`rev_common.classify`).
- **Lower bound for B0, B1, B2.** These are deterministic given CS and V, so
  they do not vary in selection. Their spread comes from evaluation scenarios
  only. That still makes them valid paired comparators.

## 4. Methods (fixed K = exactly K distinct positions unless stated)

| Id | Name | Definition |
|---|---|---|
| B0 | NominalGreedy | Submitted coverage-first greedy. Stops at nominal saturation (reported at its own device count, separately). |
| B1 | CoverageRedundancy | B0, then lexicographic redundancy completion to K: maximize #gauges reaching 1, then 2, then 3 … distinct-position views ≥ τ; ties by Σ best V. |
| B2 | GreedyComposite | 0.5·coverage + 0.3·quality + 0.2·min(views, 2)/2 over the critical gauges, filled to K. |
| B3 | ExpectedGreedy | Max mean thresholded coverage over the selection scenarios. |
| B4 | RiskAwareGreedy | Max E_thr − λ·CVaR_0.2(outage fraction), λ = 1. |
| B5 | ReliabilityGreedy | Submitted surrogate: E_soft + Service − 0.25·CVaR_0.2(outage in gauges). No N-1 in ranking. |
| B5n | ReliabilityGreedyNorm | B5 with CVaR normalized by \|critical\| (w_risk = 1/24). |
| B6 | RobustMaxMin | Max worst-scenario thresholded coverage, ties by E_thr. |
| RND | RandomFeasible | Uniform, seeded by (7, r, K). |

N-1 variants are in WP3 (§7).

## 5. Budgets and metrics

- **Budgets.** K ∈ {9, 10, 12, 15, 20, 30}.
- **Metrics** (held-out evaluation set, critical gauges, target 0.5):
  - nominal coverage;
  - expected coverage;
  - worst-case coverage;
  - CVaR_0.2 outage (gauges);
  - expected outage;
  - service probability;
  - N-1 resilience (unrestricted and achievable);
  - selection runtime;
  - device count;
  - distinct positions;
  - selected pose indices.
- **Primary endpoints.** Held-out expected coverage and CVaR outage at K = 15,
  for B5 and B5n against each of B1, B2, B3, B4. All other K are secondary.

## 6. Sensitivity (WP2)

**One-at-a-time levels** (others at nominal):

| Factor | Levels |
|---|---|
| pose σ (m) | 0, 0.02, 0.05, 0.10 |
| yaw σ (°) | 0, 2, 5, 10 |
| independent occlusion | 0, 0.05, 0.10, 0.20 |
| zone occlusion | 0, 0.05, 0.10, 0.20 |
| failure | 0, 0.02, 0.05, 0.10 |
| lighting | none (nominal 1.0); submitted mix; harsh mix |

The harsh lighting mix is nominal 0.4, dim 0.3, glare 0.2, low_contrast 0.1,
with the same multipliers.

**Combined levels:**

- **low.** pose 0.01, yaw 1, occlusion 0.025, zone 0.025, failure 0.01,
  submitted lighting.
- **high.** pose 0.05, yaw 5, occlusion 0.125, zone 0.125, failure 0.05,
  harsh lighting.

**Justification.** The levels bracket the submitted assumption from switched
off to about ×5 (pose, failure) or ×4 (occlusion). No level is chosen from
results.

**Two arms per level:**

- **matched.** Select and evaluate under the level.
- **misspecified.** Select under the nominal (submitted) model, evaluate under
  the level.

Each level uses 10 replications, K ∈ {10, 15, 20}, and methods B1, B2, B3, B4,
B5, B5n. B0 is included at its own count.

**Convergence** (r = 0, K = 15):

- evaluation scenarios S_eval ∈ {100, 250, 500, 1000, 2500, 5000};
- selection scenarios S_sel ∈ {50, 100, 200, 500}.

## 7. N-1 ablation (WP3)

**Variants:**

- **(A) B5.** No N-1 in ranking.
- **(B) B5+N1.** w_n1 = 1 on N-1 computed over the *achievable* critical gauges
  (≥ 2 supporting positions), evaluated every step.
- **(C) B5+N1lazy.** Re-rank the top-M = 50 candidates of the B5 surrogate with
  the full objective.
- **(D) B5n+N1.**

**Reference.** A swap local search on the full objective (including achievable
N-1), started from B5, is the near-oracle. The exhaustive oracle on the full
objective is run on reduced instances with n ∈ {20, 30, 40} candidates and
k ≤ 4.

**Measures:**

- selected-set Jaccard against B5;
- every §5 metric;
- runtime;
- peak memory;
- scaling over candidate counts {250, 500, 1000, 2130}.

The reduced instances take the top-n candidates by surrogate gain.

**Reporting rule.** A gap is reported only against an oracle of the *same*
objective.

## 8. Decision rules (scientific gate)

- **G1. Superiority.**
  - SURVIVES if B5 or B5n is `better` than every one of B1–B4 on both primary
    endpoints at K = 15.
  - QUALIFIED if it is better than some and `inconclusive` against the rest.
  - UNSUPPORTED if it is `worse` than, or `inconclusive` against, the
    strongest of them on both endpoints.
- **G2. Stability.** The K = 15 ordering of B5/B5n against the strongest
  baseline must keep its sign at all sensitivity levels except "switched off"
  levels. Otherwise it is reported as level-dependent.
- **G3. N-1.** Including N-1 "materially changes" the solution if the paired CI
  of any primary endpoint or of N-1_achievable excludes 0.
- **G4. Ceiling.**
  - The 23/24 ceiling SURVIVES only if no refined candidate under the stated
    mounting policy gives MyGauge20 a second supporting position.
  - Otherwise it is "candidate-set-dependent".
- **G5. Headline numbers.** The 9-vs-15 numbers are replaced by
  corrected-model, held-out, multi-replication values whenever those differ
  beyond their CI.

## 9. Deviations log

(none yet)

### WP2 (sensitivity) — logged 2026-11-28 before the sweep was run

Seen before writing these entries: the pre-freeze smoke (§0.3) and a WP2 timing smoke,
`experiments/sensitivity/raw/S000-smoke` (r = 0 only, corrected, levels `nominal` and
`combined_high`). Neither is used in any reported result.

- **WP2-D1 (G2 operationalization; §8 did not define "strongest baseline" or "sign").**
  For each primary endpoint separately (held-out expected coverage; CVaR_0.2 outage), the
  *strongest baseline* is the B1–B4 method with the best mean over the 10 replications at
  the `nominal` level, K = 15, corrected model. It is fixed across levels. "Sign" is the
  sign of the mean paired (over r) difference B5 − strongest and B5n − strongest. G2 holds
  for a (method, endpoint, arm) if that sign is the same at every non-switched-off level
  as at `nominal`. Switched-off levels: pose 0, yaw 0, occlusion 0, zone 0, failure 0,
  lighting none. The primary G2 arm is **matched**; misspecified is reported alongside.
  Two secondary readings are also reported, never in place of the primary one: a
  CI-aware reading (no level where the `classify` result is the significant opposite of the
  nominal one), and a per-level strongest baseline.
- **WP2-D2 (addition).** Supplementary levels `only_none`, `only_pose` (pose 0.02 m +
  yaw 2°), `only_occlusion` (0.05 + zone 0.05), `only_lighting` (submitted mix),
  `only_failure` (0.02) replicate the submitted `<source>_only` ablation
  (`gauge_exp_11_reliability.py:395-415`) held-out, to re-test "occlusion dominates the
  fragility" (risk D2). They are not part of G2.
- **WP2-D3 (scope).** The `as_submitted` scenario model is run only at `nominal`, the pose
  and yaw levels, and the `only_*` levels, to show D2. All other levels use `corrected` only.
- **WP2-D4 (convergence detail).** S_eval nesting uses the first S scenarios of one
  seed-2000 set of 5,000 (scenario s depends only on (seed, s)). The S_sel ∈ {50,100,200,500}
  selections (seed 1000, nested prefixes) are evaluated on the 5,000-scenario set. As a
  secondary, labelled quantity, the 5,000 set is split into five disjoint 1,000 blocks to
  show Monte-Carlo dispersion at the preregistered S_eval.
- **Note (not a deviation).** Switching a factor off changes which random draws the other
  factors consume, so different levels do not share common random numbers. Comparisons
  *within* a level (methods, arms) are paired; comparisons *across* levels are not.

### WP1 / WP3 (equal budget and N-1 ablation) — logged 2026-11-28

Disclosure: WP1-D1 was written **after** run `EB01-CSv1` had been processed. The overlap
it resolves was found when the G1 code was applied to that run. Both readings are
reported in `reports/EQUAL_BUDGET_REPORT.md` §4. WP3-D1…D5 were written before the
full WP3 run (`N1-01-CSv1`). Only smoke runs on r = 0 had been seen at that point
(scratch, not reported).

- **WP1-D1 (G1 clause order; §8 did not order the clauses or define "strongest").**
  - *Strongest baseline.* For each primary endpoint, the strongest baseline is the B1–B4
    method with the best mean at K = 15, under the same model. This is the same
    definition as WP2-D1.
  - *Order of evaluation.*
    1. SURVIVES: all 8 (baseline, endpoint) classifications are `better`.
    2. UNSUPPORTED: `worse` or `inconclusive` against the strongest baseline on both
       endpoints.
    3. QUALIFIED: at least one `better`, none `worse`.
    4. Otherwise, "not covered".
  - *Why the order matters.* "Better than some and inconclusive against the rest" and
    "inconclusive against the strongest on both endpoints" can both hold. They do for
    B5n on CS-v1. UNSUPPORTED is applied because the reviewers' question is
    superiority over the strongest baseline.
  - *Verdict.* The overall verdict is the better of B5 and B5n.
- **WP1-D2 (addition).** Each selection is also evaluated in-sample, on its selection
  scenarios (`insample:*` rows in `independent_eval.csv`). In-sample values are never
  used for a G1 comparison.
- **WP3-D1 (implementation).** The A–D variants use `experiments/n1_ablation/n1_core.py`,
  a vectorized re-implementation of the B5 ranking terms plus an incremental
  leave-one-out N-1. It is validated in `validate_n1_core.py` (ALL PASS, log next to it):
  - with w_n1 = 0 it reproduces `baselines.select('B5')` and `('B5n')` exactly at K = 30
    on r = 0;
  - its incremental N-1 equals brute force in 480 checks, 123 of them non-zero;
  - its N-1 agrees with `rev_common.evaluate` on the held-out tensor.
- **WP3-D2 (computation shortcut).**
  - *Greedy prefixes.* The greedy variants are deterministic and prefix-consistent
    (validated). Each runs once to K = 30, and the K ∈ {10, 15, 20} selections are its
    prefixes. The runtime reported at K is the cumulative time to step K.
  - *Local search.* Swap local search is run separately for each K.
- **WP3-D3 (reduced instances).** "Top-n by surrogate gain" is implemented as follows:
  - rank candidates by their single-camera value of the B5 surrogate (the first greedy
    step) on the selection scenarios;
  - keep the best pose per distinct position;
  - take the top n.

  The oracle uses k ∈ {2, 3, 4}. For n ≤ 50, the lazy variant C is identical to B
  (M = 50 ≥ n).
- **WP3-D4 (addition, labelled).** `LSn` is a swap local search on the D objective, started
  from B5n. It is not preregistered and is reported only as a secondary reference for D.
- **WP3-D5 (local search definition).** Best-improvement 1-swap over all (selected,
  available) pairs. Distinct positions are kept. It stops when no swap improves J by
  more than 1e-12, with a cap of 100 passes. It is a local optimum, not an exact one.
  Improvements it finds are reported as lower bounds on the greedy optimality gap.

### WP4 (2026-11-28): candidate generation and refinement

All entries below are disclosed in `reports/CANDIDATE_REFINEMENT_REPORT.md`.

- **WP4-a. Dial ray points.**
  - Finding: the shipped CS-v1 matrix was raycast with the *pre-2026-07-30*
    bbox-ring dial sampler (`util.py@b01449c`), not with the area-weighted mesh
    sampler that the code and the manuscript now describe.
  - Evidence:
    - `visibility_export.npz` mtime 2026-07-28 predates the fix commit e01794f.
    - Isaac 6.0.1 with the ring points reproduces all 1,139,280 shipped
      (pose, gauge) ray counts exactly.
  - Decision: CS-v2 uses the current sampler (`random.seed(42)`), which is what
    §1's "same ray rules" names. Robustness is reported over three further mesh
    seeds and over the ring points.
- **WP4-b. CS-v2 density.**
  - The CS-v1 raw points (`candidate_points.npy`, 2025-11-17) predate the
    tracked generator. Their realized in-band density is 12,981 points. The
    current code default (50 samples/mesh) gives 52,627.
  - Decision: CS-v2 uses 12 samples/mesh, which gives 12,621 in-band points
    and matches CS-v1, so that only the §1 fixes differ.
  - The 50/mesh draw is kept as a refinement variant, `cs_v2_dense50`. It is
    not raycast and is not a primary dataset.
- **WP4-c. Point prefilter.** §1 does not list the CS-v1 point prefilter
  (`filter_points_using_multiple_prims_intersection`, gauge-frame frustum). It
  is replaced by a lossless necessary-condition prefilter. Every point that the
  original prefilter keeps is also kept by the new one (4,900 of 4,900).
- **WP4-d. Classification.** The pre-registered limitation classes
  (MOUNTING_POLICY.md §7) had no class for "removed by a defective prefilter".
  The observed mechanism for MyGauge20 and for MyGauge10/16/17/21 is the D4
  prefilter, so the class **prefilter-induced** was added after the results.
  MOUNTING_POLICY.md was not edited, and its sha256 stays a2c955b9….
- **WP4-e. Shortlist cap.**
  - CS-v2 has 6,220 poses with V ≥ τ (CS-v1: 2,130). The 2,500 shortlist cap
    in `gauge_exp_11.shortlist`, used by `rev_common.load_scene_cs_v1`, binds
    and keeps the highest-coverage poses.
  - WP4 does not change this. Consumers of CS-v2 must state it.
- **WP4-f. Critical set.** Under CS-v2, 28 gauges are valid (CS-v1: 24). The
  ceilings are reported against both the CS-v1 critical set (24) and the CS-v2
  set (28).

### Coordinating author — logged 2026-11-28 after WP4 report, before any CS-v2 placement run

- **ORC-D1 (shortlist cap).** `rev_common.load_scene_cs_v1` gained `cap=` (default 2500 = unchanged CS-v1 behaviour; `test_reproduce_submitted.py` still ALL PASS; new sha256 `fa86ecc7…`). CS-v2 runs use `cap=None` (all 6,220 shortlisted poses). The 2,500 cap was a tractability device that never bound on CS-v1; on CS-v2 it would drop poses by a coverage heuristic, so it is removed rather than letting it bias the candidate set.
- **ORC-D2 (critical set).** On CS-v2 the critical set is the 28 gauges reachable on CS-v2 (WP4-f). CS-v1 and CS-v2 results are therefore not directly comparable in absolute terms; both are reported, never averaged. A secondary CS-v2 evaluation restricted to the 24 CS-v1 critical gauges is reported for continuity.
- **ORC-D3 (CS-v2 primary status).** CS-v2 placement results are labelled PROVISIONAL until the independent WP4 audit passes.

### WP2 on CS-v2 — logged 2026-11-28 before the CS-v2 sweep was run (PROVISIONAL, ORC-D3)

Seen before writing: timing smoke `experiments/sensitivity/raw/S002-smoke-csv2` (r = 0; nominal, combined_high). Not used in results.

- **WP2-D5 (reduced scope, coordinating-author instruction).** CS-v2 sensitivity uses
  `experiments/sensitivity/sweep_csv2.py`, which is a copy of `sweep.py`. `sweep.py` itself
  is unchanged.
  - Model and levels: corrected model only, all 25 levels (20 from §6 plus the `only_*`
    levels of WP2-D2).
  - Arms: the matched arm at every level, and the misspecified arm only at `combined_low`
    and `combined_high`.
  - Methods and budgets: K ∈ {10, 15, 20}, B0–B5n, 10 replications, same seeds as CS-v1.
  - Convergence study: not run.
  - G2 uses the WP2-D1 rule unchanged. The strongest baseline is re-determined on CS-v2 at
    nominal, K = 15.
  - Secondary metrics (ORC-D2): held-out metrics restricted to the 24 CS-v1 critical gauges,
    labelled `crit24_SECONDARY`.
- **ORC-D4 (min mounting separation; logged after WP4 audit condition C4, before any CS-v2 placement result was seen by the coordinating author).** `baselines.py` gained `set_min_distance(d)` (default 0.0 = unchanged preregistered behaviour). CS-v2 is reported in two arms: d = 0 (preregistered) and d = 0.10 m (all selected positions pairwise ≥ 10 cm apart, enforced by `_PositionBlocker`). N-1/redundancy claims on CS-v2 are quoted from the d = 0.10 m arm. The 2.0 m far limit is planar depth (audit C3); strict-view sensitivity (Euclidean ≤ 2 m, ≤ 60° off-normal) accompanies any 28/28 or 24/24 statement.

### Author decisions and new preregistered analysis — logged 2026-11-28 (after the WP-D report, before any run of the analysis below)

- **Author decisions (corresponding author):** (1) put the revision workspace under version control (done — satisfies WP4 audit C1); (2) the revised paper presents the reproducible pre-deployment risk audit as the contribution and compares selectors neutrally, with the normalized objective (B5n) described as the correction of the submitted one; (3) frame strictly as geometric observability planning and add a resolution-aware sensitivity analysis (below).
- **ORC-P1 (resolution-aware visibility sensitivity; WP5-px).** Visibility matrix V_px = V · 1[projected case diameter ≥ 17.5 px] · 1[view angle ≤ 35°], the 5%-FS readable-envelope rule fitted on the 2026-10-22 bench session (`experiments/real_image_validation/processed/envelope_5pct.json`), using mesh-derived dial normals and the planner camera (60° vertical FOV). Sensor heights H ∈ {480, 1080} px. Candidate sets CS-v2 (primary, cap=None, min separation 0.10 m) and CS-v1 (secondary). Critical set recomputed on V_px (gauges with any V_px ≥ τ); gauges lost relative to V are reported. Methods B0, B1, B3, B4, B5, B5n at K ∈ {10, 15, 20, 30}; 10 replications; same seeds and corrected scenario model as §3. Reported: (i) reachable gauges under V_px vs V; (ii) held-out metrics under V_px for plans selected on V_px; (iii) plans selected on plain V evaluated under V_px (what the geometric planner misses). Labelled `p_source = visibility_proxy + bench_envelope_filter`; the envelope comes from one bench gauge, so this is a sensitivity analysis, not readability validation.
- **WP3-D6 (CS-v2 execution; logged before any CS-v2 WP3 result was seen).**
  - *Aborted run.* Run `N1-02-CSv2` (d = 0) was aborted after r = 0…3 had finished
    K = 10 only. That partial K = 10 output was written but not examined, and it is
    not used. The reason for the abort was to restructure the runner so that the
    0.75 GB held-out tensor is built only after all selections are made.
  - *Memory limit.* A cross-process flock semaphore keeps at most 4 evaluation
    tensors in memory, as required. This also covers WP1
    `EB03` and audit runs.
  - *Restructure check.* The restructure is verified to reproduce `N1-01-CSv1`
    r = 0, K = 10/15 bit-for-bit (selections and held-out metrics).
  - *Runs.* The CS-v2 reruns are `N1-03-CSv2-d0` and `N1-04-CSv2-d10`.
- **WP3-D7 (ORC-D4 in n1_core).**
  - `n1_core.Objective` accepts `positions` and `min_distance`. Availability uses
    the same rule as `_PositionBlocker`: same `pos_id` blocked and distance
    ≥ d required. The exhaustive oracle checks pairwise feasibility under the
    same rule.
  - `validate_min_distance.py` (ALL PASS) shows that n1_core greedy reproduces
    `baselines.select('B5'/'B5n')` exactly after `set_min_distance(d)` on CS-v2
    r = 0, K = 30, for d ∈ {0, 0.10}.
  - In the d = 0.10 arm, selected pairs are ≥ 0.10 m apart. In the d = 0 arm,
    the closest selected pairs are 0.8–3.3 cm apart.
- **WP1-D3 (CS-v2 continuity).** On CS-v2, every method is additionally evaluated
  on the 24 CS-v1 critical gauges, mapped by prim path (ORC-D2). This is a
  secondary metric and is never used for G1.
- **WP4-g. DT replan demo adaptations.** See REPLAN_DEMO_REPORT §7. The demo
  uses the CS-v2 pipeline (not `gauge_exp_13`), B3 at K = 15, and targets
  MyGauge21 for E2 (MyGauge20 is no longer weak in CS-v2). Both edit rules
  were fixed before any export.
- **WP4-h. Self-hit artifact.**
  - Found during the demo: the CS-v1/CS-v2 ray origin lies on the mount
    surface (bothSides = True), so PhysX can return the mount itself at
    distance 0. This is BVH-state dependent.
  - A 2 cm forward-standoff diagnostic raises the CS-v2 readable pairs from
    10,573 to 44,222.
  - CS-v2 is not changed. A normal-offset re-export would be a new,
    preregistered candidate set.

### ORC-D5 — CS-v3 export (ray-origin standoff), logged 2026-11-28 after WP4-h, before any CS-v3 export

- **Defect.** D19 (ray self-occlusion at the mount surface).
- **CS-v3 definition.** Identical to CS-v2 (same sampled surface points, mounting policy MP-1, yaws, pitch 0, seed 20261128, dial points, ray rule, τ = 0.5), except the camera/ray origin is the sampled surface point displaced by s = 0.03 m along the outward normal of the mesh triangle it was sampled from. The outward side is the side the camera faces: sign chosen so the normal has non-negative dot product with the camera forward vector; if |dot| < 0.1 (camera looking along the surface) use the normal side with free space, determined by a 5 cm probe ray. s = 0.03 m approximates half the depth of a small fixed IoT camera housing.
- **Validity checks, reported for every pose.** (a) The segment surface point → origin is unobstructed (no hit other than the mount mesh); poses failing (a) are dropped with reason code `standoff_blocked`. (b) Bit-identical rerun. (c) Control: with s = 0, CS-v3 reproduces CS-v2 exactly.
- **Sensitivity.** s ∈ {0.01, 0.03, 0.05} m; s = 0.03 is primary, fixed now.
- **Status.** CS-v3 becomes primary only after an independent audit (same checklist as WP4). Until then CS-v1 and CS-v2 results are reported as tiers affected by D19. If CS-v3 passes, WP1, WP3, the WP2 subset and ORC-P1 are rerun on CS-v3 with unchanged protocol (scripts already take `--cs`), and CS-v1/CS-v2 results move to the supplement as the corrected-defect trail.
- **WP4-i. CS-v3 implementation details for ORC-D5.** Logged by the WP4 team before
  any CS-v3 export.
  1. **Triangle normals.** CS-v2 did not store them. They are re-derived by
     replaying the CS-v2 seeded sampler and recording each sampled triangle
     (`gen_cs_v3_poses.py`); the replayed points are asserted bit-identical to
     `cs_v2_raw_samples.npz`. The normal is the unit world
     `cross(B − A, C − A)`, and 0 of the 8,495 are degenerate.
  2. **Sign rule as written.** If |n·f| ≥ 0.1, sign = sign(n·f). Otherwise a
     5 cm probe ray is cast from p ± 1 mm·n along ±n. The side with the
     farther first hit (no hit = ∞) is chosen, and ties go to +n.
  3. **Validity check (a).** PhysX `raycast_closest` from the origin back
     toward p, length s − 1 mm. A first hit that is not the mount mesh marks
     the pose `standoff_blocked`. Such poses are dropped from the export and
     listed in the sidecar with the reason code.
  4. **Prefilters.**
     - The D4-fixed pose prefilter is evaluated at the ray origin. For grazing
       poses, the side is only known after the probe, so a pose is kept if
       either candidate origin passes (a superset).
     - The lossless *point* prefilter stays as in CS-v2, at the surface point.
       Its 1 mm margin is smaller than s, so a point within s of the edge of
       reachability could be missed. This is accepted, so that the points stay
       identical to CS-v2.
  5. **Export format.**
     - `positions` is the mount surface point, so `pos_ids` groups the poses
       of one mount, as in CS-v2.
     - The ray origins, the chosen normal sign and the status are stored in
       the sidecar `cs_v3_*_counts.npz`.
     - The scenario model therefore sees the mount point, which is at most
       s = 3 cm from the optical centre.
- **ORC-D6 (standoff-blocked rule; logged after the CS-v3 export, before any CS-v3 placement run).** About 49% of prefiltered poses fail the preregistered origin check at s = 0.03 (in a 40-pose sample: 24 blocked by a sibling mesh piece of the same CAD part, 16 by an adjacent part within 3 cm). Decision: the preregistered rule stays primary (it can only remove candidates, never add visibility). A sensitivity variant CS-v3-samepart treats any mesh sharing the mount's CAD-part parent prim as the mount for the origin check; it is reported alongside, never as primary. CS-v2 is superseded by D19 as a placement dataset; its completed results are kept as the defect trail and are not extended.
- **WP3-D8.** CS-v2 WP3 runs N1-03/N1-04 stopped on coordinating-author instruction when CS-v2 was superseded by D19. Partial (3/10, 5/10 replications, no oracle). Analyzed only as a superseded record. EB02/EB03/OA02/OA03 CS-v2 outputs are likewise D19-affected.
- **WP2-D6 (CS-v2 closed, D19).** On coordinating-author instruction, `WP2-S003-csv2` was stopped after
  17 of its 25 levels, at a level boundary after `light_none`.
  - Not run: `light_harsh`, `combined_low`, `combined_high` and the `only_*` levels, so the
    CS-v2 misspecified arm and dominance ablation do not exist.
  - The completed levels are reported only as "CS-v2 (superseded, D19-affected)".
  - A CS-v3 rerun is prepared but not started, pending the CS-v3 audit. It uses
    `sweep_csv3.py`, which evaluates only the selected candidate columns of each
    held-out chunk. That evaluation is exact: `validate_column_restriction.py` reproduces
    the CS-v1 full-tensor metrics with a maximum absolute difference of 0.0.
- **WP1-D4 / WP3-D9 (memory; prepared for CS-v3, logged before any CS-v3 result).**
  - *Restricted evaluation.* Held-out evaluation now runs after all selections are
    made, on a tensor restricted to the union of selected candidate columns
    (`experiments/equal_budget/eval_restricted.py`). Scenarios are still drawn for
    the full candidate set, in chunks of 50.
  - *Validation.* The restricted tensor is bit-identical to
    `scenario_tensor_chunked(...)[:, cols, :]` and gives identical metrics
    (`validate_eval_restricted.py`, ALL PASS). The restructured runners
    reproduce EB01 (18/18 records) and N1-01 (r = 0, K = 10/15) exactly.
  - *Effect.* Peak RSS per CS-v3 replication is about 1.2 GB.
  - *Smoke tests.* CS-v3 smoke runs (r = 0, scratch directory) are pipeline tests
    only and are not results.
- **ORC-D7 (CS-v3 WP3 scope; logged before any CS-v3 WP3 result).** Greedy N-1 variants A–D run at all K ∈ {10, 15, 20, 30} in both separation arms (d = 0 and 0.10 m). The swap local-search near-oracles (LS, LSn), which are references and not methods under test, run only at K ∈ {15, 30} and only in the d = 0.10 m arm, the arm from which N-1 claims are quoted (ORC-D4). Reason: the projected 6–8 h runtime of the full grid on 13,574 candidates. The exhaustive oracle on reduced instances is unchanged.
- **ORC-D8 (CS-v3 primary; strict variant; logged after the CS-v3 audit PASS WITH CONDITIONS, before any CS-v3 placement result).** CS-v3 (s = 0.03, sha256 5af86ca4…) is the primary candidate set. Audit condition C1: 5,673 kept poses have an origin→surface segment that crosses the mount mesh itself (camera behind a thin sheet of its own mount). A sensitivity variant **CS-v3-strict** also drops those poses (21,515 readable pairs; 28 valid; 28/28). Placement sensitivity on CS-v3-strict and CS-v3-samepart: WP1 only, corrected model, d = 0.10 m, all K, 10 replications. Never primary, never averaged with CS-v3. Manuscript wording follows the audit's allowed text (CSV3_INDEPENDENT_AUDIT.md); BVH stability is claimed only for the tested edit.
- **WP2-D7 (CS-v3 WP2 scope; logged before any CS-v3 WP2 result).** Seen before writing this
  entry: timing smoke `raw/S004-smoke-csv3` (r = 0, combined_high). It is not used in results.
  - Run: `WP2-S005-csv3` with `sweep_csv3.py`, on CS-v3 (sha256 5af86ca4…, cap=None, 28
    critical gauges), corrected model.
  - Levels: all 25 (the 20 levels of §6 plus the 5 `only_*` levels of WP2-D2).
  - Arms: matched at every level; misspecified at nominal (identical to matched),
    combined_low and combined_high.
  - Budgets and methods: K ∈ {10, 15, 20}, B0–B5n, 10 replications, same seeds as CS-v1.
  - Minimum mounting separation: d = 0, as preregistered. The ORC-D4 d = 0.10 m arm governs
    N-1 claims, and WP2 makes none.
  - Analysis: G2 by WP2-D1, with the strongest baseline re-determined on CS-v3. The dominance
    re-test uses the `only_*` levels. Secondary metrics on the 24 CS-v1 critical gauges.
  - Not run: the convergence study and the as_submitted model.
- **ORC-D9 (primary separation arm for G1 display; logged POST HOC, after EB04/EB05 CS-v3 results were seen; flagged by the Phase-5 independent review, finding M3).**
  - ORC-D4 assigned the d = 0.10 m arm to N-1/redundancy claims only. The preregistered arm for the equal-budget verdict (G1) is d = 0.
  - The revised manuscript nevertheless displays the d = 0.10 m arm (EB05) in its K = 15 table, because exact-coordinate distinctness counts mounts 1 cm apart as distinct cameras (D18).
  - This choice was made after both arms were seen. It is therefore disclosed as a post-hoc presentation choice, and the manuscript must report the G1 verdict for both arms.
  - The verdict (UNSUPPORTED) is the same in both. The one difference must be stated: ReliabilityGreedy-N vs ExpectedGreedy is inconclusive on both endpoints at d = 0.10 m and **worse on both** at d = 0 (preregistered).
- **Correction to the deviation-timing statement.** Not every deviation was logged before the runs it affected. WP1-D1 was written after EB01 was processed, and WP4-d, ORC-D6 and ORC-D9 were logged after related outputs were seen. The deviation entries themselves record this. The manuscript must not say "all deviations were logged before the affected runs".

### Round-2 analyses (independent-review priorities; logged 2026-12-02 before any of them was run)

- **ORC-D10 (N-1 existence below K = 20; reviewer request).** The CS-v3 finding "N-1 is zero for every selector at K ≤ 15" was established for the nine evaluated selectors only. This analysis asks whether *any* placement attains non-zero achievable N-1 below K = 20.
  - Data: CS-v3 (sha256 5af86ca4…), 28 critical gauges, both separation arms (d = 0 and d = 0.10 m).
  - K*: minimum number of cameras (distinct positions; separation enforced as pairwise conflicts) such that every critical gauge is seen with nominal V ≥ τ by at least two selected cameras. Solved exactly by MILP (scipy.optimize.milp / HiGHS, 600 s limit; the gap is reported if not proven optimal). The solution is re-checked by direct recount.
  - K_LB: the same with V > 0 instead of V ≥ τ. Every disturbance factor in the scenario model is multiplicative or zeroing (`reliability.scenario_probability`), so a camera with V = 0 has P = 0 in every scenario. A placement with fewer than K_LB cameras therefore has N-1 = 0 in every scenario; this is a valid lower bound.
  - N-1-first plan, run only for the budgets K ∈ {10, 15} with K ≥ K*: start from the MILP double cover and fill to K with ExpectedGreedy on the selection scenarios (seed 1000 + r, S = 100). Held-out evaluation (seed 2000 + r, S = 1000), 10 replications, paired against ExpectedGreedy at the same K and arm; paired t-CIs; classify() for better / worse / inconclusive.
  - Decision rule: if K* ≤ 15, the manuscript states that N-1 is attainable below K = 20, reports what it costs in expected coverage and CVaR, and states that none of the nine selectors attains it. If K* > 15, it states that no placement with fewer than K* cameras double-covers every gauge nominally, and uses K_LB for the scenario-level bound. In either case the sentence "below K = 20 N-1 is a question of budget alone" is removed.
- **ORC-D11 (resolution-aware result promoted; reviewer request).** No new runs. The existing held-out V^px results (`tables/px_heldout_metrics.csv`, CS-v3, H ∈ {480, 1080}, K ∈ {10, 15, 20, 30}, ExpectedGreedy, 10 replications) are shown as a main-text figure. Quantities reported as generated macros: ExpectedGreedy expected coverage under V; the same plan under V^px over all 28 gauges and over the V^px-reachable gauges; a plan selected on V^px; the smallest K at which the V^px-selected plan exceeds the V-selected plan at K = 30. No result is selected after inspection: every K and both H are shown.
- **ORC-D12 (bench pose-matched validation; reviewer request).** Targets: camera–gauge pairs of the K = 15 ExpectedGreedy plans selected on V and on V^px (CS-v3, d = 0.10 m, r = 0), at 480 and 1080 px, described by viewing angle and projected case diameter. About 10 targets are stratified as inside, near (within 20% of an edge) and outside the frozen 5%-FS envelope (≥ 17.5 px, ≤ 35°), and fixed before capture. Viewing angle is reproduced on the Dual-CR5 bench; projected size by downsampling, as in the earlier downsampled analysis. Reader frozen as before. Primary outcome: the fraction of readings within 5% FS per target, compared with the envelope prediction (inside → success ≥ 0.8). Accuracy of the prediction with Wilson 95% CIs. Labelling: a bench reproduction of facility view geometry (angle and pixel size), not facility images; occlusion, background and lighting of the facility are not reproduced. If no data are captured, nothing is reported as a result.

- **ORC-D13 (editorial restructure; logged 2026-12-09, after all results had been seen).** No new runs and no change to any measurement. Post hoc summaries of existing outputs added for presentation:
  - (i) replication-level 95% t-intervals (df = 9, t = 2.262) of the ORC-D11 headline values. Source: PX02-CSv3 `r*.json`, ExpectedGreedy, d = 0.10 m, all 28 V-reachable gauges as denominator.
  - (ii) paired differences between the V^px-selected and V-selected plans at K = 15, and between the V^px-selected plan at K = 10 and the V-selected plan at K = 30, at 480 and 1080 px.
  - (iii) paired differences of CoverageRedundancy, GreedyComposite, RiskAwareGreedy and RobustMaxMin from ExpectedGreedy at K = 15 (EB05-CSv3-d10 `independent_eval.csv`), shown in main-text Fig. 4a. Those of ReliabilityGreedy(-N) reproduce the preregistered `paired_differences.csv`.
  - (iv) counts of visible pairs failing the envelope on size only, angle only, or both (`vpx_summary.json`).

  The resolution-aware analysis (ORC-P1, a sensitivity analysis) is presented as the main result, as decided in ORC-D11. Disclosed in manuscript Sec. IV-D and supplement Sec. S1.

- **ORC-D14 (envelope-threshold sensitivity; logged 2026-12-09, before running; post hoc, prompted by an external review).** The ORC-D11 headline results have already been seen; this run tests whether they depend on the coarse thresholds $(d_0, \theta_0) = (17.47\,\text{px}, 35^\circ)$.
  - **Grid.**
    - At H = 480: d0 ∈ {12.13, 17.47, 24.26} px (the tested downsampling levels adjacent to and including d0; 12.13 px failed the bench criterion, so it is a lenient bound), × θ0 ∈ {25°, 35°, 45°} (±10°).
    - At H = 1080: d0 = 17.47 px × θ0 ∈ {25°, 35°, 45°}.
    - 12 variants; (17.47, 35°) reproduces PX02-CSv3 and serves as a check.
  - **Protocol.** Unchanged from PX02-CSv3:
    - CS-v3, d = 0.10 m, ExpectedGreedy only, K ∈ {10, 15, 30};
    - selection seeds 1000+r (S = 100) and held-out seeds 2000+r (S = 1000), r = 0..9;
    - plans selected on V or on the variant's V^px;
    - both scored on the variant's V^px over all 28 V-reachable gauges.
  - **Decision rule.** The main-text conclusion "at 480 px, selecting on V^px beats selecting on V, and a 10-camera V^px plan exceeds a 30-camera V plan" is called robust for a 480-px variant if both of the following paired 95% t-intervals (df = 9) exclude 0 in the stated direction:
    - (a) K15(V^px) − K15(V) > 0;
    - (b) K10(V^px) − K30(V) > 0.

    The number of variants meeting (a) and (b) is reported, and every failure is named. The 1080-px variants are reported descriptively. No threshold is re-chosen on the basis of this run.
  - **Script.** `experiments/px_sensitivity/run_px_thresholds.py`, run PX03-thr.
  - **Outcome (added after the run).**
    - The (17.47 px, 35°) variant reproduces PX02-CSv3 (max abs difference 3.3e-16).
    - At 480 px, (a) holds in 9 of 9 variants and (b) in 7 of 9. (b) is not separable at (12.13 px, 35°) and (12.13 px, 45°).
    - At 1080 px, (a) holds in 3 of 3 and (b) only at 25°.
    - Reported in manuscript Sec. V-B (one sentence) and supplement Sec. S10, Table S5. Thresholds unchanged.
