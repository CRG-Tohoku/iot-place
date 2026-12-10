"""Map GaugeRTF selected (camera, gauge) pairs onto the bench-derived empirical reading envelope.

Plain python3 + numpy. Imports (never edits) repo modules: readability.py (the planner's own geometry functions),
iot_selection_data.py, and experiments/common/rev_common.py (paths).

In this repository only ``load_geometry`` is used (by ``px_sensitivity/build_vpx.py``); the bench
images and the envelope fit are not distributed, only the fitted envelope JSON (data/envelope/).

Takes ANY list of pose indices so later selections (e.g. experiments/equal_budget/) can be mapped:

    python3 map_selected_views.py --selections-json ../../original_submission/paper_run_reliability/selections.json \
        --keys NominalGreedy_K10 ReliabilityGreedy_K15 --envelope processed/envelope.json --out processed/mapping
    python3 map_selected_views.py --poses 3305 9704 17984 --label custom --envelope processed/envelope.json ...
    python3 map_selected_views.py --poses-file sel.json --index-space shortlist ...   # indices into the 2,130 shortlist

Index space: `full` (default) = row of data/cs_v1/visibility_export.npz (37,976 poses), which is what
gauge_exp_11_reliability.py writes into selections.json; `shortlist` = row of the tau-shortlist used by rev_common.

A pair is listed when the planner calls it geometrically visible: V_full[pose, gauge] >= tau (0.5). For each pair the
planner's own quantities are recomputed with the planner's camera model (ReadabilityConfig: FOV-y 60 deg, 480 px
image height, gauge diameter = bbox extent 0.0725 m) and MESH-DERIVED dial normals (gauge_geometry_with_normals.npz).
The submitted pipeline's yaw-derived normals are reported alongside (wrong for 18/30 gauges; see risk register).

The envelope (from analyze_bench.py) is expressed in projected gauge-case diameter in pixels and viewing angle, so a
planner pair and a bench image are compared in image pixels across the dial, not in metres (the planner camera has
f = 415.7 px; the D435 colour camera f = 605.5 px).
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import rev_common as rc  # noqa: E402  (adds REPO to sys.path)
from iot_selection_data import load_visibility_export  # noqa: E402
from readability import (ReadabilityConfig, compute_angle_quality, compute_distance,  # noqa: E402
                         compute_fov_visibility, compute_projected_size_px, compute_size_quality,
                         compute_view_angle_deg, gauge_diameter_from_extents, gauge_normals_from_yaw)


def load_geometry(paths):
    gy = np.load(rc.GEO_YAW, allow_pickle=True)
    gn = np.load(rc.GEO_NORMALS, allow_pickle=True)
    iy = {str(p): i for i, p in enumerate(gy["gauge_paths"])}
    inn = {str(p): i for i, p in enumerate(gn["gauge_paths"])}
    oy = np.array([iy[p] for p in paths]); on = np.array([inn[p] for p in paths])
    return dict(centers=np.asarray(gy["centers"], float)[oy],
                diameter=gauge_diameter_from_extents(np.asarray(gy["extents"], float)[oy]),
                n_yaw=gauge_normals_from_yaw(np.asarray(gy["gauge_yaw_deg"], float)[oy]),
                n_mesh=np.asarray(gn["gauge_normals"], float)[on])


def envelope_prob(env, px, ang):
    """P(correct reading) from the bench logistic model, and the threshold-rule membership."""
    c = env["logistic"]["coef"]
    z = c[0] + c[1] * np.log(np.maximum(px, 1e-6)) + c[2] * ang
    p = 1.0 / (1.0 + np.exp(-z))
    ru = env["rule"]
    if ru["min_case_px"] is None or ru["max_angle_deg"] is None:
        rule = np.zeros(np.shape(px), bool)
    else:
        rule = (px >= ru["min_case_px"]) & (ang <= ru["max_angle_deg"])
    support = (px >= env["support"]["min_case_px"]) & (px <= env["support"]["max_case_px"]) & \
              (ang <= env["support"]["max_angle_deg"])
    return p, rule, support


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selections-json")
    ap.add_argument("--keys", nargs="*", default=[])
    ap.add_argument("--poses", nargs="*", type=int)
    ap.add_argument("--poses-file", help="JSON list of indices, or {label: [indices]}")
    ap.add_argument("--label", default="custom")
    ap.add_argument("--index-space", choices=["full", "shortlist"], default="full")
    ap.add_argument("--envelope", required=True, nargs="+", help="one or more envelope JSONs (criteria)")
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--alt-image-height", type=int, default=1080,
                    help="sensitivity: same FOV, higher-resolution sensor (projected px scale linearly)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    sets = {}
    if a.selections_json:
        sel = json.load(open(a.selections_json))["selections"]
        for k in a.keys:
            sets[k] = sel[k]
    if a.poses:
        sets[a.label] = a.poses
    if a.poses_file:
        obj = json.load(open(a.poses_file))
        sets.update(obj if isinstance(obj, dict) else {a.label: obj})
    if not sets:
        sys.exit("no selections given")

    exp = load_visibility_export(cache_path=rc.VIS_EXPORT)
    V = np.asarray(exp.V, float)
    paths = [str(p) for p in exp.gauge_paths]
    geo = load_geometry(paths)
    cfg = ReadabilityConfig()
    if a.index_space == "shortlist":
        from gauge_exp_11_reliability import shortlist
        idx_map = shortlist(V, rc.TAU, 2500)
    envs = [json.load(open(p)) for p in a.envelope]
    os.makedirs(a.out, exist_ok=True)
    rows, summary = [], {}
    for name, poses in sets.items():
        full = np.array([int(idx_map[i]) if a.index_space == "shortlist" else int(i) for i in poses])
        pos = np.asarray(exp.positions, float)[full]; yaw = np.asarray(exp.yaws, float)[full]
        dist = compute_distance(pos, geo["centers"])
        ang_m = compute_view_angle_deg(pos, geo["centers"], geo["n_mesh"])
        ang_y = compute_view_angle_deg(pos, geo["centers"], geo["n_yaw"])
        px = compute_projected_size_px(dist, geo["diameter"], cfg.fov_y_deg, cfg.image_height_px)
        fov = compute_fov_visibility(pos, yaw, geo["centers"], cfg)
        sq = compute_size_quality(px, cfg.min_size_px, cfg.max_size_px)
        score_m = sq * compute_angle_quality(ang_m, cfg.min_angle_deg, cfg.max_angle_deg)
        vis = V[full] >= a.tau
        ci, gj = np.nonzero(vis)
        set_rows = []
        for i, j in zip(ci, gj):
            r = dict(selection=name, pose_index_full=int(full[i]), pos_id=int(exp.pos_ids[full[i]]), gauge=paths[j],
                     gauge_index=int(j), V=round(float(V[full[i], j]), 4), fov_visible=bool(fov[i, j]),
                     distance_m=round(float(dist[i, j]), 4), view_angle_mesh_deg=round(float(ang_m[i, j]), 2),
                     view_angle_yaw_deg=round(float(ang_y[i, j]), 2), projected_case_px=round(float(px[i, j]), 2),
                     planner_geom_score_mesh=round(float(score_m[i, j] * fov[i, j]), 4))
            alt = px[i, j] * a.alt_image_height / cfg.image_height_px
            r[f"projected_case_px_{a.alt_image_height}p"] = round(float(alt), 2)
            for env in envs:
                t = env["criterion"]
                for tag, pv in (("", px[i, j]), (f"_{a.alt_image_height}p", alt)):
                    p, rule, sup = envelope_prob(env, np.array([pv]), np.array([ang_m[i, j]]))
                    r[f"p_correct_{t}{tag}"] = round(float(p[0]), 4)
                    r[f"in_rule_{t}{tag}"] = bool(rule[0])
                    r[f"in_support_{t}{tag}"] = bool(sup[0])
                    r[f"in_logistic80_{t}{tag}"] = bool(p[0] >= 0.8 and sup[0])
            set_rows.append(r)
        rows += set_rows
        n = len(set_rows)
        s = dict(n_cameras=len(full), n_pairs=n, n_gauges_covered=len({r["gauge"] for r in set_rows}),
                 distance_m=[min(r["distance_m"] for r in set_rows), float(np.median([r["distance_m"] for r in set_rows])),
                             max(r["distance_m"] for r in set_rows)],
                 case_px=[min(r["projected_case_px"] for r in set_rows),
                          float(np.median([r["projected_case_px"] for r in set_rows])),
                          max(r["projected_case_px"] for r in set_rows)],
                 angle_mesh_deg=[min(r["view_angle_mesh_deg"] for r in set_rows),
                                 float(np.median([r["view_angle_mesh_deg"] for r in set_rows])),
                                 max(r["view_angle_mesh_deg"] for r in set_rows)],
                 n_pairs_angle_mesh_gt90=sum(r["view_angle_mesh_deg"] > 90 for r in set_rows))
        for env in envs:
            t = env["criterion"]
            s[t] = dict(
                frac_pairs_in_rule=sum(r[f"in_rule_{t}"] for r in set_rows) / n,
                frac_pairs_in_logistic80=sum(r[f"in_logistic80_{t}"] for r in set_rows) / n,
                frac_pairs_in_support=sum(r[f"in_support_{t}"] for r in set_rows) / n,
                mean_p_correct_pairs=float(np.mean([r[f"p_correct_{t}"] for r in set_rows])),
                gauges_with_any_pair_in_rule=len({r["gauge"] for r in set_rows if r[f"in_rule_{t}"]}),
                gauges_with_any_pair_in_logistic80=len({r["gauge"] for r in set_rows if r[f"in_logistic80_{t}"]}),
                alt_resolution=dict(
                    image_height_px=a.alt_image_height,
                    frac_pairs_in_rule=sum(r[f"in_rule_{t}_{a.alt_image_height}p"] for r in set_rows) / n,
                    frac_pairs_in_logistic80=sum(r[f"in_logistic80_{t}_{a.alt_image_height}p"] for r in set_rows) / n,
                    frac_pairs_in_support=sum(r[f"in_support_{t}_{a.alt_image_height}p"] for r in set_rows) / n,
                    mean_p_correct_pairs=float(np.mean([r[f"p_correct_{t}_{a.alt_image_height}p"] for r in set_rows]))),
                gauges_best_p_correct={g: max(r[f"p_correct_{t}"] for r in set_rows if r["gauge"] == g)
                                       for g in sorted({r["gauge"] for r in set_rows}, key=lambda x: int(x.split("MyGauge")[1]))})
        summary[name] = s
    with open(os.path.join(a.out, "pairs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    json.dump(dict(summary=summary, envelopes=a.envelope, vis_export=rc.VIS_EXPORT,
                   vis_export_sha256_16=rc.sha256_file(rc.VIS_EXPORT)[:16], tau=a.tau,
                   planner_camera=dict(fov_y_deg=cfg.fov_y_deg, image_height_px=cfg.image_height_px,
                                       focal_px=cfg.image_height_px / (2 * np.tan(np.radians(cfg.fov_y_deg) / 2)))),
              open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1)[:6000])


if __name__ == "__main__":
    main()
