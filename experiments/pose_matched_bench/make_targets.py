"""ORC-D12: fix the bench pose-matching targets BEFORE any capture.

Source views: camera-gauge pairs (V >= tau) of the K = 15 ExpectedGreedy plans of PX02-CSv3, replication 0,
d = 0.10 m, selected on V and on V^px, at H = 480 and 1080 px.  Each pair is described by the planner's own
geometry (readability.py, mesh-derived dial normals, CS-v3 ray origins): viewing angle and projected case diameter.

Stratification against the frozen 5%-FS envelope (case >= 17.47 px and angle <= 35 deg):
  inside   both conditions met, neither within 20% of its edge
  near     within 20% of an edge (px in [0.8, 1.2] x 17.47 or angle in [28, 42] deg)
  outside  the rest
Targets: 4 inside, 3 near, 3 outside, chosen deterministically as quantiles of (angle, px) within each stratum
among pairs whose angle the bench can reproduce (<= 50 deg, the range of the bench sessions).

Bench mapping: the viewing angle is reproduced physically; the projected size by area downsampling of the bench
image (run_downsample_reader.py), factor s = target_px / measured bench case_px.

    python3 make_targets.py
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(EXP, "common"))
sys.path.insert(0, os.path.join(EXP, "px_sensitivity"))
sys.path.insert(0, os.path.join(EXP, "real_image_validation"))
import rev_common as rc  # noqa: E402
from build_vpx import CS, ENV, ray_origins  # noqa: E402
from map_selected_views import load_geometry  # noqa: E402
from readability import (ReadabilityConfig, compute_distance, compute_projected_size_px,  # noqa: E402
                         compute_view_angle_deg)

RAW = str(rc.paths.RESULTS / "px_sensitivity" / "PX02-CSv3" / "raw" / "CS-v3" / "r0.json")
BENCH_MAX_ANGLE = 50.0
N_PER = {"inside": 4, "near": 3, "outside": 3}


def stratum(px, ang, rule):
    p0, a0 = rule["min_case_px"], rule["max_angle_deg"]
    near = (0.8 * p0 <= px <= 1.2 * p0) or (0.8 * a0 <= ang <= 1.2 * a0)
    if near:
        return "near"
    return "inside" if (px >= p0 and ang <= a0) else "outside"


def main():
    rule = json.load(open(ENV))["rule"]
    d = dict(np.load(CS["CS-v3"], allow_pickle=False))
    paths = [str(p) for p in d["gauge_paths"]]
    geo = load_geometry(paths)
    cfg = ReadabilityConfig()
    org = ray_origins("CS-v3", d)
    V = np.asarray(d["V"])
    recs = json.load(open(RAW))
    pairs = {}
    for x in recs:
        if x["K"] != 15 or x["method"] != "B3" or abs(x["min_distance_m"] - 0.10) > 1e-9:
            continue
        H = int(x["H"])
        for p in x["selected_pose_indices"]:
            for g in np.flatnonzero(V[p] >= rc.TAU):
                dist = float(compute_distance(org[p:p + 1], geo["centers"][g:g + 1])[0, 0])
                ang = float(compute_view_angle_deg(org[p:p + 1], geo["centers"][g:g + 1], geo["n_mesh"][g:g + 1])[0, 0])
                px = float(compute_projected_size_px(np.array([[dist]]), geo["diameter"][g:g + 1], cfg.fov_y_deg, H)[0, 0])
                key = (H, int(p), int(g))
                e = pairs.setdefault(key, dict(H=H, pose_index=int(p), gauge=paths[g], distance_m=round(dist, 4),
                                               view_angle_deg=round(ang, 2), case_px=round(px, 2),
                                               V=round(float(V[p, g]), 3), plans=[]))
                e["plans"].append(x["arm"])
    rows = list(pairs.values())
    for e in rows:
        e["stratum"] = stratum(e["case_px"], e["view_angle_deg"], rule)
        e["plans"] = "+".join(sorted(set(e["plans"])))
    ok = [e for e in rows if e["view_angle_deg"] <= BENCH_MAX_ANGLE]
    targets = []
    for s, n in N_PER.items():
        pool = sorted((e for e in ok if e["stratum"] == s), key=lambda e: (e["view_angle_deg"], e["case_px"], e["H"], e["pose_index"]))
        if not pool:
            continue
        idx = np.unique(np.round(np.linspace(0, len(pool) - 1, n)).astype(int))
        targets += [pool[i] for i in idx]
    for i, t in enumerate(targets, 1):
        t["target_id"] = f"T{i:02d}"
        t["prediction_5pct"] = "success" if (t["case_px"] >= rule["min_case_px"] and t["view_angle_deg"] <= rule["max_angle_deg"]) else "failure"
    cols = ["target_id", "stratum", "prediction_5pct", "view_angle_deg", "case_px", "H", "distance_m", "V", "gauge", "pose_index", "plans"]
    with open(os.path.join(HERE, "targets.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for t in targets:
            w.writerow({k: t[k] for k in cols})
    with open(os.path.join(HERE, "all_pairs.csv"), "w", newline="") as f:
        cols2 = [c for c in cols if c not in ("target_id", "prediction_5pct")]
        w = csv.DictWriter(f, fieldnames=cols2)
        w.writeheader()
        for e in sorted(rows, key=lambda e: (e["H"], e["pose_index"], e["gauge"])):
            w.writerow({k: e[k] for k in cols2})
    summ = dict(rule=rule, envelope_sha256=rc.sha256_file(ENV), source=os.path.relpath(RAW, HERE),
                n_pairs=len(rows), n_pairs_bench_angle=len(ok),
                strata={s: sum(e["stratum"] == s for e in rows) for s in N_PER}, n_targets=len(targets))
    json.dump(summ, open(os.path.join(HERE, "targets_meta.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))
    for t in targets:
        print(t["target_id"], t["stratum"], t["prediction_5pct"], t["view_angle_deg"], t["case_px"], t["H"], t["plans"])


if __name__ == "__main__":
    main()
