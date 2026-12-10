# Pre-Deployment Risk Assessment of IoT Camera Networks for Industrial Gauge Monitoring

This is the reproducibility package for the paper of the same name by R. Bezerra, K. Ohno, S. Tadokoro and
K. Yamazaki, submitted to the IEEE Internet of Things Journal (under review). Project page:
https://connected-robotics.github.io/iot-place

The paper treats IoT camera placement for analog-gauge monitoring as a **pre-deployment risk assessment**. The pipeline
works as follows:

1. A semantic CAD model of the facility (Isaac Sim / PhysX; not synchronized with the plant) yields a per-(camera pose, gauge) geometric visibility matrix
   `V`.
2. Eight fixed-budget selectors are compared at an **equal camera budget** `K` = 15; the coverage-first
   NominalGreedy plan is reported separately at its nine-camera saturation budget.
3. Each placement is scored on **held-out** simulated disturbances: pose and yaw error, occlusion, zone occlusion,
   camera failure and lighting. The scores are expected coverage, CVaR outage, worst-case coverage, service
   probability and N-1 resilience.

The repository contains everything needed to:

- **Run a quick demo on a CPU in a few minutes.** It runs one replication of the paper's main comparison. It needs
  only Python, numpy and matplotlib.
- **Reproduce the paper's held-out results** from the included visibility matrices: 10 replications per
  experiment, with the exact flags of the runs reported in the paper.
- **Read the Isaac Sim export code** that produced the matrices. Running it is optional and needs the scene, which is
  not included (see [`isaac/`](isaac/README.md)).

> **What the numbers mean.** Every metric is **geometric visibility**: the probability that the PhysX
> line-of-sight geometry survives the modelled disturbances. It is **not** gauge-reading accuracy. See
> [Limitations](#limitations).

## Contents

```
README.md  LICENSE  CITATION.cff  requirements.txt
demo.py                 one replication (r = 0), K = 15, CS-v3, eight selectors + NominalGreedy, held-out
reproduce.sh            full reproduction (all experiments, 10 replications), then the analysis scripts
src/                    core library (unchanged numerics): scenario model, selectors, evaluation
  paths.py              repository-relative data locations (env-overridable)
  reliability.py, reliability_selection.py, selection_core.py, readability.py,
  iot_selection_data.py, gauge_exp_11_reliability.py (shortlist), readability_calibration.py
experiments/
  common/               rev_common.py (scene loading, scenario tensors, evaluate, CIs), baselines.py (B0..B6, RND)
  equal_budget/         WP1 equal-budget comparison (Table I)              run_ / analyze_ / eval_restricted
  n1_ablation/          WP3 N-1 ablation, exhaustive oracle, scaling      run_ / analyze_ / n1_core
    existence/          ORC-D10 minimum double cover (MILP, needs scipy)
  sensitivity/          WP2 25-level sensitivity sweep + convergence study
  px_sensitivity/       ORC-P1 resolution-aware matrix V^px                build_vpx / run_px / analyze_px
  real_image_validation/map_selected_views.py   (only load_geometry is used, by build_vpx)
  pose_matched_bench/    ORC-D12 bench check of the envelope on selected views (see its README)
data/                   visibility matrices, gauge geometry, V^px, bench envelope, SHA256SUMS
results/                shipped processed outputs behind the paper's tables (CSV/JSON)
tests/                  checksums; demo == stored values; processed results == Table I
tools/compare_tables.py diff re-generated tables against results/tables
isaac/                  Isaac Sim export code (optional; scene not included)
docs/PREREGISTRATION.md the frozen protocol and its logged deviations
```

## Install

Python 3.10 or newer. Only numpy and matplotlib are required.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # numpy, matplotlib
pip install pytest                       # for the tests
pip install scipy                        # optional: only for the N-1 existence MILP
```

The original results were produced with Python 3.12.3 and numpy 1.26.4. The demo and the tests also reproduce the
stored values exactly under numpy 2.x (see [Verification](#verification)).

## Quick demo

```bash
python demo.py --quick    # about 1 min:   S_eval = 200 held-out scenarios
python demo.py            # about 3-4 min: S_eval = 1000, reproduces the stored r = 0 values exactly
```

The demo runs one replication (r = 0) of the displayed arm of Table I:

- candidate set CS-v3, K = 15, with selected positions at least 0.10 m apart;
- the corrected scenario model;
- selection on S_sel = 100 scenarios (seed 1000), then held-out evaluation on S_eval = 1000 independent scenarios
  (seed 2000);
- the eight fixed-budget selectors and the NominalGreedy reference (which stops at nine cameras);
- for ExpectedGreedy, the resolution-aware check at 480 px. It shows the plan selected on V scored under V^px, and
  a plan selected on V^px itself.

It prints the table below and writes `demo_out/demo.png` and `demo_out/demo_results.json`. One replication shows no
spread: the paper's claims rest on 10 replications with paired CIs (see `reproduce.sh`).

```
Held-out results, CS-v3, K=15, d=0.10 m, r=0, S_eval=1000 (geometric visibility proxy)
method                     dev   E[cov]     CVaR    worst  service   N-1ach
B0 NominalGreedy             9   0.8251   11.935    0.179    0.042    0.000
B1 CoverageRedundancy       15   0.9270    6.445    0.250    0.302    0.000
B2 GreedyComposite          15   0.9407    5.890    0.250    0.400    0.000
B3 ExpectedGreedy           15   0.9603    4.600    0.250    0.621    0.000
B4 RiskAwareGreedy          15   0.9593    4.625    0.250    0.616    0.000
B5 ReliabilityGreedy        15   0.9565    4.960    0.250    0.596    0.000
B5n ReliabilityGreedyNorm   15   0.9570    4.850    0.321    0.578    0.000
B6 RobustMaxMin             15   0.9410    5.540    0.393    0.392    0.000
RND RandomFeasible          15   0.5518   16.385    0.071    0.000    0.000

ExpectedGreedy under the resolution-aware matrix V^px (480 px; 22 gauges reachable under V^px)
  selected on V, scored under V^px       E[cov] 0.4391  CVaR 15.630
  selected on V^px, scored under V^px    E[cov] 0.9069  CVaR 6.420
```

The columns are:

- **dev:** cameras placed;
- **E[cov]:** expected fraction of the 28 critical gauges visible;
- **CVaR:** CVaR at 0.2 of the number of gauges in outage;
- **worst:** worst-scenario coverage;
- **service:** probability that all critical gauges are visible;
- **N-1ach:** probability that every gauge with at least 2 supporting positions survives the worst single-camera
  loss.

B0 stops at nominal saturation (9 cameras), which is the point of including it.

## Full reproduction

```bash
./reproduce.sh                 # check, eb, n1, sens, px, existence, compare (in that order)
./reproduce.sh eb              # or any subset of the steps
DRY_RUN=1 ./reproduce.sh       # print the exact commands
JOBS=4 ./reproduce.sh          # worker processes (default 4; ~1.2-1.5 GB RAM each)
```

Each step reruns the experiments with the flags of the paper's runs (recorded in each `run_stamp.json` under
`results/`). It then runs the analysis scripts.

**Where outputs go.**

- **Raw outputs:** `experiments/<study>/runs/<RUN_ID>/`. The scripts refuse to overwrite an existing run directory.
- **Tables and figures:** `reproduced/` (override with `IOTPLACE_OUT`).
- **Comparison:** `./reproduce.sh compare` diffs `reproduced/tables` cell by cell against the shipped
  `results/tables`.

The full sequence takes several hours on CPU with 4 processes:

| Step | Approximate time |
|---|---|
| WP1 | 3–4 h |
| WP3 | 5–6 h |
| WP2 | ~4 h |
| ORC-P1 | ~1 h |

**Seeds.** Replication r uses selection scenarios `UncertaintyConfig(seed = 1000 + r, n_scenarios = 100)`, and
held-out scenarios `seed = 2000 + r, n_scenarios = 1000`. Scenario s of a set draws from
`numpy.random.default_rng([seed, s])`, so scenario sets nest and can be built in chunks without changing the draws.
r = 0..9. CIs are two-sided 95% t-intervals over the 10 replications, or over paired per-replication differences.

## Run IDs, paper tables and scripts

| Paper item | Run ID | Command (in `reproduce.sh`) | Shipped output |
|---|---|---|---|
| **Table I** and **Fig. 5** (K = 15, CS-v3, d = 0.10 m, held-out, mean [95% CI]; all selectors in Table S3, Fig. S2); budget attribution in Sec. V-C | EB05-CSv3-d10 | `run_equal_budget.py --cs-id CS-v3 --cap none --continuity --min-distance 0.10`, then `analyze_equal_budget.py --tag CSv3_d10` | `results/tables/tableB_equal_budget_CSv3_d10.csv`; `results/equal_budget/EB05-CSv3-d10/` (processed and per-replication raw JSON) |
| Preregistered d = 0 arm, superiority verdict for both arms (Sec. V-C) | EB04-CSv3-d0 | same, `--min-distance 0.0` | `results/tables/tableB_equal_budget_CSv3_d0.csv` |
| Candidate-set variants (Sec. S4) | EB06-CSv3samepart-d10, EB07-CSv3strict-d10 | `--cs-id CS-v3-samepart` / `CS-v3-strict`, corrected model | `results/tables/tableB_equal_budget_CSv3{samepart,strict}_d10.csv` |
| Submitted candidate set (Sec. S4) | EB01-CSv1 | `--cs-id CS-v1` (shortlist cap 2500) | `results/tables/tableB_equal_budget.csv` |
| Budget attribution, paired differences, verdicts | EB05 / EB04 | `analyze_equal_budget.py` | `results/equal_budget/*/processed/{paired_differences,decomposition,g1_verdict}` |
| N-1 in the ranking, local search, oracle gaps, scaling (Sec. V-D; Sec. S8, Fig. S4) | N1-06-CSv3-d10 (quoted), N1-05-CSv3-d0, N1-01-CSv1 | `run_n1_ablation.py` / `analyze_n1.py` | `results/tables/n1_*_CSv3_d10.csv`; `results/n1_ablation/` |
| Minimum double cover: no N-1 below 15 cameras; N-1-first plan at K = 15 (Sec. V-D; Sec. S8) | ORC-D10 | `n1_existence.py export`, `milp` (scipy), `plan`, `report` | `results/n1_ablation/existence/{milp_results.json,summary.json,raw/}` |
| Stability across disturbance levels (Sec. V-D; Sec. S7, Fig. S3) | WP2-S005-csv3 | `sweep_csv3.py`, `analyze.py --suffix _csv3 --conv-id none` | `results/sensitivity/*_csv3.*`; `results/tables/sens_*_csv3.csv` |
| Scenario-count convergence (r = 0, CS-v1) | WP2-C001-convergence | `convergence.py` | `results/sensitivity/WP2-C001-convergence/`; `results/tables/sens_convergence.csv` |
| Resolution-aware placement: **Fig. 3 (c, d)**, Sec. V-B, abstract; Sec. S10, Fig. S6 | PX02-CSv3 (CS-v3), PX01 (CS-v1 part) | `build_vpx.py`, `run_px.py`, `analyze_px.py --run PX01 PX02-CSv3`; Fig. 3 (c, d): `tools/plot_fig3cd.py` | `results/tables/px_*.csv`; `results/px_sensitivity/` |
| Envelope-threshold sensitivity, post hoc (Sec. V-B; Sec. S10, Table S5) | PX03-thr (ORC-D14) | `run_px_thresholds.py --run-id PX03-thr`, `analyze_thresholds.py --run-id PX03-thr` | `results/tables/table_px_thresholds.tex`; `results/px_sensitivity/PX03-thr/` (per-replication raw JSON, summary; the 12 threshold-variant V^px matrices are rebuilt by the run) |
| Pose-matched bench check of the envelope, three captures (Sec. V-A, Fig. 4; Sec. S14, Table S6, Fig. S8) | ORC-D12 | `make_targets.py`, `pool.py`, `make_table.py` (`analyze.py` needs the in-house reader and bench images, on request) | `results/pose_matched_bench/` |

Notes on the table:

- **Variable names.** The equal-budget figure (`figA_equal_budget_CSv3_d10`), the N-1 figure
  (`figC_n1_ablation_CSv3_d10`), the sensitivity figure (`figB_sensitivity_csv3`) and the V^px figure
  (`figG_px_sensitivity`) are regenerated into `reproduced/figures/`. Paper macros use the selector ids
  B0..B6/B5n/RND (`experiments/common/baselines.py`). In the paper, ReliabilityGreedy-N is B5n.
- **ORC-D10 outputs.** The MILP stage needs scipy; the shipped results were produced with scipy 1.17 (HiGHS), all four
  integer programs solved to proven optimality. Rerunning `plan` writes to `experiments/n1_ablation/existence/out/`.

## Data

All files are listed with their sha256 in `data/SHA256SUMS` (`cd data && sha256sum -c SHA256SUMS`).

| File | Content |
|---|---|
| `data/cs_v3/visibility_export_cs_v3.npz` | **CS-v3, primary candidate set**. 30,176 poses × 30 gauges. There are 5,080 mount positions with 18 yaws each, and the ray origin sits 3 cm off the mount surface. 13,574 poses see at least one gauge (V ≥ 0.5), and there are 28 critical gauges. sha256 `5af86ca415e31207dcbc1c9c09f889e77f1bec7168dcdde7204859fff60ba7e8`. |
| `data/cs_v3/visibility_export_cs_v3_{strict,samepart}.npz` | Sensitivity variants of the ray-origin validity check (EB06, EB07) |
| `data/cs_v3/*_metadata.json` | Export metadata: funnel counts, support per gauge, policy hash |
| `data/cs_v3/cs_v3_s0.03_counts.npz` | Raw ray counts and ray origins for CS-v3. `build_vpx.py` needs the origins. |
| `data/cs_v1/visibility_export.npz` | **CS-v1, the submitted candidate set**. 37,976 poses, of which the 2,130-pose shortlist is used; 24 critical gauges. |
| `data/geometry/gauge_geometry_with_{yaw,normals}.npz` | Gauge centres, extents, yaw, and mesh-derived dial normals |
| `data/vpx/CS-v{3,1}_H{480,1080}_visibility_export.npz`, `vpx_summary.json` | Resolution-aware matrices V^px = V · 1[projected case diameter ≥ 17.47 px] · 1[view angle ≤ 35°] |
| `data/envelope/envelope_5pct.json` | Bench-derived 5%-of-full-scale reading envelope that defines the V^px rule. It was fitted on one bench gauge; the bench images are not distributed. |

**Format.** Each `visibility_export*.npz` has the keys `V` (poses × gauges, fraction of the 10 dial ray points with
an unobstructed first hit), `positions`, `yaws` (degrees), `pos_ids`, `unique_positions`, `gauge_paths` and `mask`.

**Modified files.** In the two geometry files, the scalar `usd_path` string was replaced by `GaugeRTF.usd`, to
remove a local path. All numeric arrays are unchanged. The original sha256 values were `ba4eaabd…` (with_yaw) and
`11db5e9e…` (with_normals).

**Not included.**

| Item | Reason |
|---|---|
| The facility USD scene | Derived from the CAD-based USD model of Walus et al., IEEE SSRR 2025; available from the authors on request |
| The Isaac intermediate files (ray points, assembly triangles, raw samples, Kit logs) | Derived from the scene |
| The superseded CS-v2 candidate set and its runs | Replaced by CS-v3 because of the ray self-occlusion defect D19 (preregistration §9). Some shipped summaries still list CS-v2 rows, labelled SUPERSEDED. |
| The bench images used to fit the envelope | In-house data |

## Verification

The commands below check this package; the results were obtained in a fresh virtual environment with numpy 2.5.5,
matplotlib 3.11.2 and pytest 9.2.0:

```bash
pytest -q          # ~4 min; most of it is the demo-equivalence test
```

| Test | Checks |
|---|---|
| `tests/test_data_checksums.py` | Every data file matches `SHA256SUMS`, and the CS-v3 hash matches the paper's reproducibility statement |
| `tests/test_demo_matches_stored.py` | The demo's r = 0 ExpectedGreedy selection and held-out metrics equal the stored EB05-CSv3-d10 values to 1e-9. Its V^px results equal the stored PX02-CSv3 values. |
| `tests/test_table2_from_processed.py` | The per-replication processed results reproduce `tableB_equal_budget_CSv3_d10.csv` and the Table I values printed in the paper |

The full demo was also checked against all nine stored EB05 r = 0 records. Selections and every held-out metric
match exactly (maximum absolute difference 0).

## Limitations

- **Geometric visibility, not gauge reading.** V counts unobstructed rays from the camera to points on the dial.
  The disturbance model perturbs that geometry. No metric here measures whether a gauge was read correctly.
- **Resolution-aware sensitivity only.** The V^px analysis applies a pixel-size and viewing-angle envelope fitted on
  one bench gauge. It is a sensitivity analysis, not a validation of readability.
- **Simulated disturbances.** Pose and yaw error, occlusion, zone occlusion, failures and lighting are simulated,
  with assumed magnitudes (`NOMINAL_UNCERTAINTY` in `experiments/common/rev_common.py`). Only relative comparisons
  under one configuration should be quoted. The sensitivity sweep brackets these magnitudes.
- **One facility model.** All results come from a single facility model (GaugeRTF). They are single-case
  observations and may not generalize to other layouts.
- **Mounts are proposals.** Candidate mounts are proposals for engineering review. The pipeline cannot verify
  structural load, vibration, walkway rules, cable routing or maintenance access.
- **Deviations are disclosed.** Protocol deviations and the order in which they were logged relative to results are
  disclosed in `docs/PREREGISTRATION.md` §9. One example is the post-hoc choice of the d = 0.10 m arm for display
  (ORC-D9).

## Citation

See `CITATION.cff`.

## Licence

The code is released under the MIT licence (`LICENSE`).

The raycast driver of the submitted (CS-v1) pipeline, `gauge_exp_4.py`, started from an NVIDIA Isaac Sim sample whose
licence does not permit redistribution, so it is not included; it is available from the authors on request. The CS-v3
export scripts in `isaac/` and every analysis in this repository run without it.
