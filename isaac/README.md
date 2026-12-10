# Isaac Sim export code (optional)

This folder holds the code that turned the facility scene into the visibility
matrices in `../data/`. Nothing else in this repository needs it. The demo, the
tests and `reproduce.sh` all start from the shipped matrices.

**The scene is not included.** The PhysX raycasts run on a USD model of the
gauge-monitoring facility (`GaugeRTF.usd`). It was derived from the CAD-based USD
model of Walus et al. (IEEE SSRR 2025) and is available from the authors on
request. Without it these scripts cannot run. They are published so that the
ray rules, the candidate-generation funnel and the mounting policy can be read
exactly as they were executed.

## Requirements

- Isaac Sim 6.0.1. The original runs used the Isaac Lab 3.0 (beta) Python environment on aarch64 Linux, with
  `LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1`.
- The USD `pxr` module, for the steps that do not need Kit.
- `GAUGERTF_USD=/path/to/GaugeRTF.usd`.
- Intermediate files go to `IOTPLACE_ISAAC_WORK`, which defaults to `isaac/work/`. See `isaac_paths.py`.

## CS-v3: the primary candidate set

`run_cs_v3_export.sh` lists the steps in order. In short:

| Step | Script | Needs |
|---|---|---|
| Gauge centres, extents, yaw and mesh dial normals | `extract_gauge_geometry.py` | pxr |
| Gauge-assembly triangles and AABBs, for mounting policy MP-1 | `dump_gauge_assemblies.py` | pxr |
| Seeded surface sampling, MP-1 rules S1/S2, lossless prefilters (CS-v2 points) | `gen_cs_v2_candidates.py --per-mesh 12`, `funnel_lib.py`, `support_lib.py` | pxr |
| CS-v2 raycast and export (control for CS-v3 at s = 0) | `kit_raycast.py`, `build_cs_v2_export.py` | Kit |
| Ray origin displaced by s = 0.03 m along the outward triangle normal | `gen_cs_v3_poses.py --s 0.03` | pxr |
| Per-(pose, gauge) dial-ray hit counts | `kit_raycast.py --normal-standoff 0.03` (strict: `--own-mount-strict`; same-part: `--samepart`) | Kit |
| Export `visibility_export_cs_v3*.npz` and metadata | `build_cs_v3_export.py --s 0.03 [--suffix _strict\|_samepart]` | numpy |

**Ray rule.** It is `util.is_gauge_readable_ray`:

- 10 area-weighted points per dial, sampled once with `random.seed(42)`;
- a 60° vertical field of view, 16:9, with a 0.1–2.0 m frustum;
- a point counts only if the first PhysX hit is the gauge's `mesh_Display` or `mesh_Pointer`.

V[pose, gauge] is the fraction of the 10 points that count.

`MOUNTING_POLICY.md` (MP-1) is the mounting policy as written before the export. Its sha256 (`a2c955b9…`) is stamped
into every export's metadata, so it is kept byte-for-byte.

## CS-v1: the submitted candidate set

The submitted pipeline's raycast driver, `gauge_exp_4.py`, is not included: it started from an NVIDIA Isaac Sim
sample whose licence does not permit redistribution. It is available from the authors on request. It used `util.py`,
`prim_frustum.py`, `physx_helpers.py`, `MyRetrievers.py`, `isaac_compat.py`, `gauge_node.py`, `methods.py` and
`evaluation.py` (included); `../src/iot_selection_data.py` converts its pickle into `visibility_export.npz`. The shipped
CS-v1 matrix was raycast with an older bounding-box-ring dial sampler (see `docs/PREREGISTRATION.md`, WP4-a), so the
current `util.py` would not reproduce CS-v1 bit for bit in any case.

## Not included

These files are derived from the scene. They are not needed for anything outside this folder:

- the scene USD;
- the dial ray points (`gauge_ray_points_seed42.npz`);
- the gauge-assembly triangles (`gauge_assemblies.npz`);
- the raw surface samples;
- the per-pose ray-count files, except `data/cs_v3/cs_v3_s0.03_counts.npz`, which supplies the CS-v3 ray origins
  used by `experiments/px_sensitivity/build_vpx.py`;
- the Kit logs.
