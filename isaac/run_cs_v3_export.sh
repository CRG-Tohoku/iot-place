#!/usr/bin/env bash
# Order of the Isaac Sim steps that produced the CS-v3 candidate set and its two
# sensitivity variants (data/cs_v3/). Reference only: it needs the facility USD,
# which is not distributed (see README.md), and Isaac Sim 6.0.1 (Isaac Lab 3.0 env).
#
#   GAUGERTF_USD=/path/to/GaugeRTF.usd ISAAC_PY=/path/to/isaac/python3 PXR_PY=python3 ./run_cs_v3_export.sh
#
# PXR_PY: any interpreter with the USD `pxr` module (no Kit / GPU needed).
# ISAAC_PY: the Isaac Sim / Isaac Lab interpreter (PhysX raycasts in Kit).
# On aarch64 the original runs used LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
: "${GAUGERTF_USD:?set GAUGERTF_USD to the scene USD}"
ISAAC_PY="${ISAAC_PY:?set ISAAC_PY to the Isaac Sim python}"
PXR_PY="${PXR_PY:-python3}"
W="${IOTPLACE_ISAAC_WORK:-$HERE/work}"
mkdir -p "$W/geometry" "$W/cs_v2" "$W/cs_v3" "$W/iot_cache" "$W/smoke"
K="$ISAAC_PY -u kit_raycast.py --checkpoint-every 10000"

# 0. Gauge geometry (centres, extents, yaw; mesh-derived dial normals) and gauge assemblies.
$PXR_PY extract_gauge_geometry.py --out "$W/iot_cache/gauge_geometry_with_yaw.npz"
$PXR_PY extract_gauge_geometry.py --display-normals --out "$W/iot_cache/gauge_geometry_with_normals.npz"
$PXR_PY dump_gauge_assemblies.py

# 1. CS-v2 candidates (seeded surface sampling, mounting policy MP-1, lossless prefilters).
$PXR_PY gen_cs_v2_candidates.py --per-mesh 12

# 2. Dial ray points: sampled once in Kit with random.seed(42) (10 per gauge) and reused by
#    every later run. The original runs sampled them during a small smoke run; any pose
#    file works (here the first 200 CS-v2 poses).
$PXR_PY - <<PY
import numpy as np
p = np.load("$W/cs_v2/cs_v2_poses.npz")
np.savez_compressed("$W/smoke/smoke_poses.npz", **{k: p[k][:200] for k in ("positions", "yaws")})
PY
$K --poses "$W/smoke/smoke_poses.npz" --out "$W/smoke/smoke_counts.npz" --check-rotation --resample-ray-points

# 3. CS-v2 raycast and export (CS-v3 is checked against it at s = 0).
$K --poses "$W/cs_v2/cs_v2_poses.npz" --out "$W/cs_v2/cs_v2_counts.npz"
$PXR_PY build_cs_v2_export.py

# 4. CS-v3 poses: ray origin displaced by s along the outward triangle normal.
for s in 0 0.03 0.01 0.05; do $PXR_PY gen_cs_v3_poses.py --s $s; done

# 5. Raycasts (s = 0 control, primary s = 0.03 + bit-identical rerun, s sensitivities).
$K --poses "$W/cs_v3/cs_v3_s0_poses.npz"    --out "$W/cs_v3/cs_v3_s0_counts.npz"    --normal-standoff 0
$K --poses "$W/cs_v3/cs_v3_s0.03_poses.npz" --out "$W/cs_v3/cs_v3_s0.03_counts.npz" --normal-standoff 0.03
$K --poses "$W/cs_v3/cs_v3_s0.03_poses.npz" --out "$W/cs_v3/cs_v3_s0.03_counts_rerun.npz" --normal-standoff 0.03
$K --poses "$W/cs_v3/cs_v3_s0.01_poses.npz" --out "$W/cs_v3/cs_v3_s0.01_counts.npz" --normal-standoff 0.01
$K --poses "$W/cs_v3/cs_v3_s0.05_poses.npz" --out "$W/cs_v3/cs_v3_s0.05_counts.npz" --normal-standoff 0.05
#    sensitivity variants of the origin check (ORC-D6 samepart, audit condition C1 strict)
$K --poses "$W/cs_v3/cs_v3_s0.03_poses.npz" --out "$W/cs_v3/cs_v3_s0.03_samepart_counts.npz" --normal-standoff 0.03 --samepart
$K --poses "$W/cs_v3/cs_v3_s0.03_poses.npz" --out "$W/cs_v3/cs_v3_s0.03_strict_counts.npz" --normal-standoff 0.03 --own-mount-strict

# 6. Exports (visibility_export_cs_v3*.npz + _metadata.json + dropped-pose sidecars).
for s in 0 0.03 0.01 0.05; do $PXR_PY build_cs_v3_export.py --s $s; done
$PXR_PY build_cs_v3_export.py --s 0.03 --suffix _samepart
$PXR_PY build_cs_v3_export.py --s 0.03 --suffix _strict
sha256sum "$W/cs_v3/visibility_export_cs_v3.npz"   # expected 5af86ca4...ba7e8 (data/SHA256SUMS)
