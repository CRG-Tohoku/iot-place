"""ORC-P1 (PREREGISTRATION.md §9): build the resolution-aware visibility matrix

    V_px = V * 1[projected case diameter >= min_case_px] * 1[view angle (mesh normals) <= max_angle_deg]

from a visibility export, for sensor heights H (same 60 deg vertical FOV, so f = H / (2 tan 30 deg)).
The rule (17.47 px, 35 deg) is read from the 5%-FS bench envelope
(data/envelope/envelope_5pct.json); geometry uses readability.py's functions with
mesh-derived dial normals and the planner's gauge diameter (bbox extent 0.0725 m).

Writes <out>/vpx/<cs>_H<H>_visibility_export.npz (<out> = paths.OUT; the shipped copies are in data/vpx/) in the visibility_export format (V, positions, yaws, gauge_paths,
pos_ids, unique_positions, mask), so rev_common.load_scene_cs_v1(path, cs_id, cap=None) recomputes the shortlist
and the critical set on V_px. p_source = visibility_proxy + bench_envelope_filter (one bench gauge; a sensitivity
analysis, not readability validation).

    python3 build_vpx.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
sys.path.insert(0, os.path.join(HERE, "..", "real_image_validation"))
import rev_common as rc  # noqa: E402
from map_selected_views import load_geometry  # noqa: E402
from readability import (ReadabilityConfig, compute_distance, compute_projected_size_px,  # noqa: E402
                         compute_view_angle_deg)

CS = {"CS-v3": str(rc.paths.CS_V3),     # primary (ORC-D5, ORC-D8)
      # SUPERSEDED (D19) and not distributed; built only if IOTPLACE_CS_V2 points at a local copy.
      "CS-v2": os.environ.get("IOTPLACE_CS_V2", str(rc.paths.DATA / "cs_v2" / "visibility_export_cs_v2.npz")),
      "CS-v1": rc.VIS_EXPORT}
CS = {k: v for k, v in CS.items() if os.path.exists(v)}
OUT_VPX = os.path.join(str(rc.paths.OUT), "vpx")
# CS-v3 `positions` are mount-surface points; the rays start at the sidecar `origins` (3 cm standoff). Export rows are
# the counts rows with status != 2 (standoff-blocked dropped), in order -- verified (positions/yaws identical).
ORIGINS = {"CS-v3": (str(rc.paths.CS_V3_COUNTS), "status", 2)}


def ray_origins(cs_id, d):
    if cs_id not in ORIGINS:
        return np.asarray(d["positions"], float)
    path, key, drop = ORIGINS[cs_id]
    c = np.load(path)
    k = c[key] != drop
    assert k.sum() == len(d["positions"])
    assert np.array_equal(c["positions"][k], d["positions"]) and np.array_equal(c["yaws"][k], d["yaws"])
    return np.asarray(c["origins"][k], float)
HEIGHTS = (480, 1080)
ENV = str(rc.paths.ENVELOPE_5PCT)


def build(cs_id, cs_path, H, rule):
    d = dict(np.load(cs_path, allow_pickle=False))
    paths = [str(p) for p in d["gauge_paths"]]
    geo = load_geometry(paths)
    cfg = ReadabilityConfig()
    pos = ray_origins(cs_id, d)
    dist = compute_distance(pos, geo["centers"])
    ang = compute_view_angle_deg(pos, geo["centers"], geo["n_mesh"])
    px = compute_projected_size_px(dist, geo["diameter"], cfg.fov_y_deg, H)
    keep = (px >= rule["min_case_px"]) & (ang <= rule["max_angle_deg"])
    V = np.asarray(d["V"])
    out = dict(d)
    out["V"] = (V * keep).astype(V.dtype)
    return out, V, keep, px, ang


def main():
    rule = json.load(open(ENV))["rule"]
    summary = dict(rule=dict(min_case_px=rule["min_case_px"], max_angle_deg=rule["max_angle_deg"]),
                   envelope=os.path.relpath(ENV, rc.REPO), envelope_sha256=rc.sha256_file(ENV), tau=rc.TAU,
                   p_source="visibility_proxy + bench_envelope_filter", sets={})
    for cs_id, path in CS.items():
        base = None
        for H in HEIGHTS:
            out, V, keep, px, ang = build(cs_id, path, H, rule)
            os.makedirs(OUT_VPX, exist_ok=True)
            fn = os.path.join(OUT_VPX, f"{cs_id}_H{H}_visibility_export.npz")
            np.savez_compressed(fn, **out)
            paths = [str(p) for p in out["gauge_paths"]]
            reach_v = (V >= rc.TAU).any(0)
            reach_px = (out["V"] >= rc.TAU).any(0)
            vis = V >= rc.TAU
            supp = lambda M: {paths[g]: int(len(np.unique(out["pos_ids"][M[:, g]]))) for g in range(len(paths))}  # noqa: E731
            base = base or dict(n_poses=int(V.shape[0]), reachable_V=int(reach_v.sum()),
                                shortlist_V=int(vis.any(1).sum()), supporting_positions_V=supp(vis))
            summary["sets"].setdefault(cs_id, dict(source=path, source_sha256=rc.sha256_file(path), **base))
            summary["sets"][cs_id][f"H{H}"] = dict(
                file=os.path.relpath(fn, rc.REPO), sha256=rc.sha256_file(fn),
                focal_px=H / (2 * np.tan(np.radians(30.0))),
                reachable_Vpx=int(reach_px.sum()),
                lost_gauges=[paths[g] for g in np.where(reach_v & ~reach_px)[0]],
                shortlist_Vpx=int((out["V"] >= rc.TAU).any(1).sum()),
                visible_pairs_V=int(vis.sum()), visible_pairs_Vpx=int((out["V"] >= rc.TAU).sum()),
                frac_visible_pairs_kept=float((out["V"] >= rc.TAU).sum() / vis.sum()),
                pairs_failing_px_only=int((vis & (px < rule["min_case_px"]) & (ang <= rule["max_angle_deg"])).sum()),
                pairs_failing_angle_only=int((vis & (px >= rule["min_case_px"]) & (ang > rule["max_angle_deg"])).sum()),
                pairs_failing_both=int((vis & (px < rule["min_case_px"]) & (ang > rule["max_angle_deg"])).sum()),
                supporting_positions_Vpx=supp(out["V"] >= rc.TAU))
            print(cs_id, H, summary["sets"][cs_id][f"H{H}"]["reachable_Vpx"], "/", base["reachable_V"],
                  "shortlist", summary["sets"][cs_id][f"H{H}"]["shortlist_Vpx"], "/", base["shortlist_V"])
    json.dump(summary, open(os.path.join(OUT_VPX, "vpx_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
