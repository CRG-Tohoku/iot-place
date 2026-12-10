# Pose-matched bench check of the reading envelope (ORC-D12; Sec. S12 of the supplement)

This check tests whether the 5%-of-full-scale reading envelope (`data/envelope/envelope_5pct.json`) predicts reading
success at the viewing angles and pixel sizes of camera views the planner actually selected.

- **Targets.** Ten camera–gauge pairs of the 15-camera ExpectedGreedy plans (CS-v3, 10 cm separation, replication 0,
  480 and 1080 px), fixed before any capture. They are stratified as inside, near and outside the envelope.
- **Bench reproduction.** On a dual-arm bench, the viewing angle was reproduced physically. The pixel size was
  reproduced by area-downsampling each frame to the target's facility case diameter.
- **Readings.** 12 needle values per target, a frozen reader, and dial localisation from arm kinematics (oracle).
- **Labelling.** This is a bench reproduction of facility view geometry on one gauge. Facility images were not
  taken, and the facility's occlusion, background, lighting and optics are not reproduced.

| File | Purpose | Runs from this repository? |
|---|---|---|
| `make_targets.py` | Regenerates `targets.csv`, `all_pairs.csv` and `targets_meta.json` from the shipped PX02-CSv3 results | yes |
| `analyze.py` | Reads each frame at facility size; `--native` gives the post hoc bench-resolution diagnostic | no: needs the in-house reader and bench images (on request) |
| `pool.py` | Post hoc frame-level pooling, writing `results/pose_matched_bench/processed_pooled.json` | yes |
| `make_table.py` | Table S6, written to `results/pose_matched_bench/table_pose_matched.tex` | yes |
| `make_figure.py` | Fig. S8 | no: needs the bench images |

## Captures

All three captures are reported. The per-capture comparison is the pre-registered outcome; the totals across captures
are a post hoc summary.

| Run | Shipped results (`results/pose_matched_bench/`) | Conditions | Agreement (Wilson 95%) |
|---|---|---|---|
| 1 | `processed`, `processed_native` | blackout background, original lamp, auto exposure | 5/10 [0.24, 0.76] |
| 2 | `processed_b`, `processed_b_native` | lamp repositioned, auto exposure | 4/10 [0.17, 0.69] |
| 3 | `processed_c`, `processed_c_native` | fixed manual exposure per view (6 of 10 views capped at the 33 ms grid maximum) | 7/10 [0.40, 0.89] |

## Deviations from the pre-registered protocol

- **Run 1, background.** It used a blackout background instead of the open background of the envelope session. This
  was logged during the capture, before any analysis.
- **Runs 2 and 3.** Each was logged before its capture, but decided after the preceding capture's results had been seen.

## Results and interpretation

- **Totals across captures (post hoc):** 12/12 predicted-unreadable target–capture pairs failed. Two of these targets
  are below the reader's detection floor after downsampling. Only 4/18 predicted-readable pairs met the 0.8 criterion.
- **Interpretation:** coverage under the resolution-aware matrix V^px is an optimistic estimate of readable coverage,
  not a guarantee.
