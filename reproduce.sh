#!/usr/bin/env bash
# Full reproduction of the paper's offline experiments (10 replications each),
# with the exact flags of the runs behind the paper. Everything runs on CPU under
# plain python3 + numpy (matplotlib for figures; scipy only for the optional
# N-1 existence MILP).
#
#   ./reproduce.sh                 # all steps, in order
#   ./reproduce.sh eb px           # only some steps: check eb n1 sens px existence compare
#   DRY_RUN=1 ./reproduce.sh       # print the commands without running them
#   JOBS=4 PYTHON=python3 ./reproduce.sh
#
# Approximate wall time with 4 worker processes (aarch64, 20 cores, 128 GB RAM):
#   eb ~3-4 h, n1 ~5-6 h, sens ~4 h, px ~1 h. Peak memory ~1.2-1.5 GB per worker.
#
# Raw outputs go to experiments/<study>/runs/<RUN_ID>/ (and experiments/sensitivity/raw/);
# the scripts refuse to overwrite an existing run directory. Tables and figures go to
# reproduced/ (override with IOTPLACE_OUT); `./reproduce.sh compare` diffs them against
# the shipped copies in results/tables/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
JOBS="${JOBS:-4}"
DATA="${IOTPLACE_DATA:-$ROOT/data}"
CS1="$DATA/cs_v1/visibility_export.npz"
CS3="$DATA/cs_v3/visibility_export_cs_v3.npz"
CS3_STRICT="$DATA/cs_v3/visibility_export_cs_v3_strict.npz"
CS3_SAMEPART="$DATA/cs_v3/visibility_export_cs_v3_samepart.npz"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

run() {
  echo "+ $*"
  if [[ -z "${DRY_RUN:-}" ]]; then "$@"; fi
}

step_check() {
  echo "== data checksums"
  (cd "$DATA" && run sha256sum -c SHA256SUMS)
}

# WP1 equal-budget comparison (Table I and supplement). EB05 is the displayed arm
# (d = 0.10 m), EB04 the preregistered d = 0 arm, EB06/EB07 candidate-set variants,
# EB01 the submitted candidate set CS-v1.
step_eb() {
  echo "== equal budget (WP1)"
  cd "$ROOT/experiments/equal_budget"
  run "$PY" run_equal_budget.py --cs "$CS3" --cs-id CS-v3 --cap none --continuity --min-distance 0.10 \
      --model corrected --model as_submitted --jobs "$JOBS" --run-id EB05-CSv3-d10
  run "$PY" run_equal_budget.py --cs "$CS3" --cs-id CS-v3 --cap none --continuity --min-distance 0.0 \
      --model corrected --model as_submitted --jobs "$JOBS" --run-id EB04-CSv3-d0
  run env REV_NO_EVAL_LOCK=1 "$PY" run_equal_budget.py --cs "$CS3_SAMEPART" --cs-id CS-v3-samepart --cap none \
      --continuity --min-distance 0.10 --model corrected --jobs "$JOBS" --run-id EB06-CSv3samepart-d10
  run env REV_NO_EVAL_LOCK=1 "$PY" run_equal_budget.py --cs "$CS3_STRICT" --cs-id CS-v3-strict --cap none \
      --continuity --min-distance 0.10 --model corrected --jobs "$JOBS" --run-id EB07-CSv3strict-d10
  run "$PY" run_equal_budget.py --cs "$CS1" --cs-id CS-v1 --model corrected --model as_submitted \
      --jobs "$JOBS" --run-id EB01-CSv1
  run "$PY" analyze_equal_budget.py --run-dir runs/EB05-CSv3-d10 --tag CSv3_d10
  run "$PY" analyze_equal_budget.py --run-dir runs/EB04-CSv3-d0 --tag CSv3_d0
  run "$PY" analyze_equal_budget.py --run-dir runs/EB06-CSv3samepart-d10 --tag CSv3samepart_d10
  run "$PY" analyze_equal_budget.py --run-dir runs/EB07-CSv3strict-d10 --tag CSv3strict_d10
  run "$PY" analyze_equal_budget.py --run-dir runs/EB01-CSv1
}

# WP3 N-1 ablation, exhaustive oracle on reduced instances, scaling.
step_n1() {
  echo "== N-1 ablation (WP3)"
  cd "$ROOT/experiments/n1_ablation"
  run "$PY" run_n1_ablation.py --cs "$CS3" --cs-id CS-v3 --cap none --continuity --min-distance 0.10 \
      --ls-K 15 30 --scaling-counts 250 500 1000 2130 13574 --jobs "$JOBS" --run-id N1-06-CSv3-d10
  run "$PY" run_n1_ablation.py --cs "$CS3" --cs-id CS-v3 --cap none --continuity --min-distance 0.0 \
      --ls-K --scaling-counts 250 500 1000 2130 13574 --jobs "$JOBS" --run-id N1-05-CSv3-d0
  run "$PY" run_n1_ablation.py --cs "$CS1" --cs-id CS-v1 --jobs "$JOBS" --run-id N1-01-CSv1
  run "$PY" analyze_n1.py --run-dir runs/N1-06-CSv3-d10 --tag CSv3_d10
  run "$PY" analyze_n1.py --run-dir runs/N1-05-CSv3-d0 --tag CSv3_d0
  run "$PY" analyze_n1.py --run-dir runs/N1-01-CSv1
}

# WP2 sensitivity sweep on CS-v3 (25 levels, matched + misspecified arms). The CS-v3
# report was generated without a convergence study (--conv-id none). The scenario-count
# convergence study (r = 0, K = 15, CS-v1; results/sensitivity/WP2-C001-convergence and
# results/tables/sens_convergence.csv) is run separately.
step_sens() {
  echo "== sensitivity (WP2)"
  cd "$ROOT/experiments/sensitivity"
  run env WP2_VIS_EXPORT="$CS3" WP2_CS_ID=CS-v3 "$PY" sweep_csv3.py --run-id WP2-S005-csv3 --reps 10 --procs "$JOBS"
  run "$PY" analyze.py --run-id WP2-S005-csv3 --conv-id none --suffix _csv3
  run "$PY" convergence.py --run-id WP2-C001-convergence
}

# ORC-P1 resolution-aware sensitivity (V^px). build_vpx.py rebuilds V^px into
# reproduced/vpx/ for comparison; the runs read the shipped data/vpx/ matrices.
step_px() {
  echo "== resolution-aware sensitivity (ORC-P1)"
  cd "$ROOT/experiments/px_sensitivity"
  run "$PY" build_vpx.py
  run "$PY" run_px.py --run-id PX02-CSv3 --cs CS-v3 --jobs "$JOBS"
  run "$PY" run_px.py --run-id PX01 --cs CS-v1 --jobs "$JOBS"
  run "$PY" analyze_px.py --run PX01 PX02-CSv3
  # ORC-D14 envelope-threshold sensitivity (post hoc; ~70 min with 5 jobs)
  run "$PY" run_px_thresholds.py --run-id PX03-thr --jobs "$JOBS"
  run "$PY" analyze_thresholds.py --run-id PX03-thr
}

# ORC-D10 N-1 existence below K = 20 (needs scipy >= 1.9 for the MILP stage).
# Its outputs are not shipped in results/.
step_existence() {
  echo "== N-1 existence (ORC-D10, optional, needs scipy)"
  cd "$ROOT/experiments/n1_ablation/existence"
  run "$PY" n1_existence.py export
  run "$PY" n1_existence.py milp
  run "$PY" n1_existence.py plan --procs "$JOBS"
  run "$PY" n1_existence.py report
}

step_compare() {
  echo "== compare reproduced tables with results/tables"
  run "$PY" "$ROOT/tools/compare_tables.py" "${IOTPLACE_OUT:-$ROOT/reproduced}/tables" "$ROOT/results/tables"
}

STEPS=("$@")
if [[ ${#STEPS[@]} -eq 0 ]]; then STEPS=(check eb n1 sens px existence compare); fi
for s in "${STEPS[@]}"; do
  case "$s" in
    check|eb|n1|sens|px|existence|compare) "step_$s" ;;
    *) echo "unknown step '$s' (use: check eb n1 sens px existence compare)" >&2; exit 2 ;;
  esac
done
