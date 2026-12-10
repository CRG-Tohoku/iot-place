# Mounting policy for CS-v2 and the WP4 refinement study

Written 2026-11-28 **before** any CS-v2 export or new refinement result was
produced, and before the existing sensitivity pickles were re-analysed for
WP4. Only scene geometry was inspected to write it: the USD hierarchy, the
floor height, and the meshes near MyGauge20. Its sha256 goes into every WP4
artifact as `policy_sha256`. A later change gets a new version number and a
row in PREREGISTRATION §9. It is never edited silently.

Policy id: **MP-1** (version 1).

## 1. What a candidate mount is

A candidate mount is a point sampled on the surface of a visible mesh under
`/World/Meshes` (`MyRetrievers.CollectAttachmentMeshes`, as in
`gauge_exp_4.py`). A camera with its own small bracket is assumed to clamp to
that surface. This is the CS-v1 notion and it is kept.

The pipeline still cannot verify structural load, vibration, walkway rules,
cable routing or maintenance access (Principle 6). Every mount in this study
is a proposal for engineering review.

## 2. Admissible surfaces

| Rule | Decision | Reason |
|---|---|---|
| S1. Gauge assembly | **Excluded.** No point may lie on any mesh in a `/World/Meshes/MyGauge<N>` subtree. That covers the dial, pointer, glass, housing, the valve handle (`mesh_IndustrialValveHandle`) and the other housing meshes. | A gauge is the instrument being measured, not a structural member. A camera clamped to it would obstruct manual reading and maintenance, and would load the instrument's own fitting. In CS-v1 these points were candidates because the sampler walks every mesh (D7). |
| S2. Instrument keep-out | **Excluded.** No point may lie within **0.05 m** of the world AABB of any gauge assembly (`MyGauge<N>` subtree). | The stems, tees and fittings that hold a gauge are separate CAD meshes outside the gauge subtree. For example, `Xform_1314/sMesh_*` sits 0.03–0.11 m below MyGauge20's dial. The CAD has no semantic label for "bracket", so a geometric keep-out stands in for one. 0.05 m is about one camera-body half-width. Inside it, a camera would touch the instrument or its handle. |
| S3. Other meshes under `/World/Meshes` | Admissible: pipes, fittings, frames, panels, walls. | Same as CS-v1. |
| S4. `/World/IgnoredMeshes`, `GroundPlane` | Not sampled. | Same as CS-v1. The sampler never walks them. |

S1 is required by PREREGISTRATION §1. S2 is an MP-1 choice. Its effect is
reported as a sensitivity, never hidden: support counts are reported with S2
on and off, and with S1 off, which is the CS-v1 policy.

## 3. Height policy

- **H0 (policy, CS-v2).** Mount height z ∈ [21.8, 22.2] m world. That is the
  submitted slab, about 0.57–0.97 m above the floor (GroundPlane z = 21.229 m).
  No documented reason to change it exists, so CS-v2 keeps it
  (PREREGISTRATION §1).
- **H-wide (labelled variant, not policy).** z ∈ [21.43, 23.23] m. That is
  0.2–2.0 m above the floor, the height a technician can reach to install a
  camera without a lift. It is the "admissible mounting-height variation" of
  the refinement study. Any result under H-wide is stamped `variant=H-wide`
  and answers one question only: is a ceiling height-policy-induced?
  **H-wide results do not decide G4.** G4 is evaluated under MP-1 = H0 + S1 +
  S2.
- The existing `height_lower`, `height_higher` and `height_multi` sensitivity
  exports use the bands [21.0, 21.4], [22.8, 23.2] and their union with H0.
  They also sample gauge assemblies (S1 violated). They are reported as
  policy-changing variants, never as CS-v1 or CS-v2.

## 4. Orientation policy

- Cameras are rigid and horizontal-axis-mounted. The yaw is free.
- **CS-v2:** 18 yaws, 0, 20, …, 340°, pitch 0. This is the CS-v1 camera
  model.
- **Refinement:** yaw steps of 5°, then 2° around the best yaw. Pitch is
  {0, −15, −30}° (downward tilt), the range of a standard tilting camera
  bracket. A tilted pose is admissible under MP-1. Pitch is an
  orientation-discretization variable, not a mounting-surface variable.

## 5. What counts as a supporting position

A pose **supports** gauge g if V[pose, g] ≥ τ = 0.5. The ray rules are
identical to CS-v1: `util.is_gauge_readable_ray`, 10 area-weighted dial
points, first PhysX hit on `<g>/Gauge/Center/mesh_Display` or `mesh_Pointer`,
frustum 60° vertical, 16:9, 0.1–2.0 m.

A **supporting position** is a mount point with at least one supporting pose.

Two supporting positions count as **distinct**, that is, as redundant mounts
for N-1, only if they are at least *d* apart. *d* is reported at 0, 5, 10 and
25 cm.

- The count at *d* is the size of a greedy maximal *d*-separated subset. It
  is a lower bound on the maximum packing.
- "Has a second distinct support at *d*" is decided **exactly**: is the
  maximum pairwise distance ≥ *d*?

The **operative threshold for G4 is d = 10 cm**. Reasons:

- Two cameras whose mounts are less than about one camera-body length apart
  share a clamp location. They also share the same local failures: a bump, a
  bracket, a cable run.
- Under the scenario model's pose σ = 2 cm, two mounts 1–2 cm apart are the
  same mount.

The values at 0, 5 and 25 cm are reported alongside. If the verdict changes
between thresholds, that is stated.

## 6. G4, applied under this policy

From PREREGISTRATION §8: the 23/24 ceiling **SURVIVES** only if no refined
candidate under MP-1 (H0, S1, S2, the yaw/pitch refinement above, the same
ray rules) gives MyGauge20 a second supporting position distinct at
d = 10 cm. Otherwise the ceiling is **candidate-set-dependent**.

## 7. Limitation classes (task 5)

Each low-support gauge (fewer than 2 distinct supporting positions at
d = 10 cm in CS-v1 or CS-v2) gets exactly one primary class, in this order of
precedence:

1. **sampling-induced.** A second distinct support appears under MP-1 at H0
   and 0° pitch, using only denser surface sampling or a local position grid.
2. **orientation-discretization.** A second support appears under MP-1 at H0
   only after finer yaw or after pitch.
3. **mounting-surface.** No second support exists under MP-1. One appears
   once S1/S2 are relaxed (gauge assemblies or keep-out allowed), or under
   H-wide. The sub-label (`-S1`, `-S2` or `-height`) names which relaxation
   was needed.
4. **occlusion.** Under every variant tried, the rays from candidate mounts
   in range reach the dial but are blocked (first hit is other geometry).
   That is, gauge points are in frustum and in range, and are occluded.
5. **impossible under modeled policy.** None of the above: no admissible
   surface within 2.0 m from which the dial is in a frustum.

Classes 4 and 5 mean *under the modeled camera and policy*. Neither is a
claim about the physical plant.
