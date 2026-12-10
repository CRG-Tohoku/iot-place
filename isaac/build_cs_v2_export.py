"""Assemble the CS-v2 visibility export from the generator's poses and the Kit
raycast counts. Writes visibility_export_cs_v2.npz, which has the same keys and
gauge_paths order as the shipped visibility_export.npz, plus
visibility_export_cs_v2_metadata.json."""
import argparse
import json
import os
import isaac_paths as ip  # noqa: E402  repository-relative paths (env-overridable)
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import support_lib as sl  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, ".."))   # repository root; Isaac helpers live next to this file, core modules in src/
sys.path.insert(0, REPO)

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=ip.work("cs_v2"))
ap.add_argument("--tag", default="cs_v2")
ap.add_argument("--out-name", default="visibility_export_cs_v2.npz")
a = ap.parse_args()

P = np.load(f"{a.dir}/{a.tag}_poses.npz")
C = np.load(f"{a.dir}/{a.tag}_counts.npz")
funnel = json.load(open(f"{a.dir}/{a.tag}_funnel.json"))
ship = np.load(ip.CS_V1)
assert np.array_equal(C["positions"], P["positions"]) and np.array_equal(C["yaws"], P["yaws"])
assert (C["counts"] >= 0).all()
gauge_paths = np.array([str(g) for g in C["gauge_paths"]], dtype=ship["gauge_paths"].dtype)
assert list(gauge_paths) == list(ship["gauge_paths"])
nrp = int(C["n_ray_points"])
V = (C["counts"].astype(np.float32) / np.float32(nrp)).astype(np.float32)
positions = P["positions"].astype(np.float64)
yaws = P["yaws"].astype(np.float64)
unique_positions, pos_ids = np.unique(positions, axis=0, return_inverse=True)
out = os.path.join(a.dir, a.out_name)
np.savez_compressed(out, V=V, positions=positions, yaws=yaws, gauge_paths=gauge_paths,
                    pos_ids=pos_ids.ravel().astype(np.int64), unique_positions=unique_positions,
                    mask=P["mask"].astype(bool))

# compatibility checks
import iot_selection_data as isd  # noqa: E402
exp = isd.load_visibility_export(cache_path=out)
summary = exp.summary()
shortlist = np.flatnonzero((V >= sl.TAU).any(axis=1))
valid = (V >= sl.TAU).any(axis=0)
rp = np.load(ip.work("geometry/gauge_ray_points_seed42.npz"))
meta = {
    "candidate_set": "CS-v2",
    "status": "produced by WP4; becomes primary only after the independent WP4 audit (PREREGISTRATION section 1)",
    "export_path": out, "sha256": None,
    "keys": sorted(["V", "positions", "yaws", "gauge_paths", "pos_ids", "unique_positions", "mask"]),
    "mask_semantics": "per-(pose,gauge) D4-fixed prefilter: >=1 dial ray point in frustum AND camera in front of the dial plane (mesh normal)",
    "funnel": dict(funnel, n_poses_raycast=int(len(V)), unique_positions_final=int(len(unique_positions)),
                   valid_gauges_tau05=int(valid.sum()),
                   valid_gauge_names=[str(g).split("/")[-1] for g in gauge_paths[valid]],
                   invalid_gauge_names=[str(g).split("/")[-1] for g in gauge_paths[~valid]],
                   shortlisted_poses_tau05=int(len(shortlist)),
                   shortlisted_positions=int(len(np.unique(pos_ids.ravel()[shortlist])))),
    "ray_rules": {"function": "util.is_gauge_readable_ray (unchanged)", "n_dial_points": nrp,
                  "dial_points": "util.get_points_around_prim_surface (area-weighted mesh sampler, current code), random.seed(42) immediately before sampling",
                  "dial_points_file": ip.work("geometry/gauge_ray_points_seed42.npz"),
                  "dial_points_sha256": None,
                  "frustum": "60 deg vertical, 16:9, near 0.1, far 2.0", "tau": sl.TAU,
                  "hit_rule": "first PhysX hit is <g>/Gauge/Center/mesh_Display or mesh_Pointer (bothSides=True)",
                  "collision": "UsdPhysics.CollisionAPI on MyRetrievers.CollectAttachmentMeshes(/World/Meshes), as gauge_exp_4.py"},
    "camera_model": {"yaws_deg": "0..340 step 20", "pitch_deg": 0,
                     "rotation": "util.compute_camera_rotation_y_axis_degree: forward (sin yaw, cos yaw, 0)"},
    "mounting_policy": {"id": "MP-1", "file": sl.POLICY_PATH, "policy_sha256": sl.policy_sha256(),
                        "height_band_m": list(sl.H0), "S1": "no gauge-assembly meshes", "S2_keepout_m": sl.KEEPOUT_M},
    "differences_vs_CS-v1": [
        "D4 orientation prefilter replaced by the facing+frustum test (mask_semantics)",
        "CS-v1 gauge-frame point prefilter replaced by a lossless necessary-condition prefilter",
        "gauge assemblies and a 5 cm keep-out excluded (MP-1 S1/S2)",
        "seeded surface sampling (numpy default_rng) at 12 samples/attachment mesh (12,621 in-band raw samples vs CS-v1's 12,981)",
        "dial ray points: CS-v1 used the pre-2026-07-30 bbox-ring sampler (util.py@b01449c); CS-v2 uses the current area-weighted mesh sampler",
    ],
    "rev_common_shortlist_cap_2500_binds": bool(len(shortlist) > 2500),
    "summary": summary,
}
import hashlib  # noqa: E402
meta["sha256"] = hashlib.sha256(open(out, "rb").read()).hexdigest()
meta["ray_rules"]["dial_points_sha256"] = hashlib.sha256(open(meta["ray_rules"]["dial_points_file"], "rb").read()).hexdigest()
meta["poses_sha256"] = hashlib.sha256(open(f"{a.dir}/{a.tag}_poses.npz", "rb").read()).hexdigest()
meta["counts_sha256"] = hashlib.sha256(open(f"{a.dir}/{a.tag}_counts.npz", "rb").read()).hexdigest()
try:
    sys.path.insert(0, os.path.join(REPO, "experiments", "common"))
    import rev_common  # noqa: E402
    meta["git_commit"] = rev_common.git_commit()
    sc = rev_common.load_scene_cs_v1(vis_export=out, cs_id="CS-v2")
    meta["rev_common_load"] = {"n_cand": int(sc.n_cand), "n_critical": int(len(sc.crit_idx)),
                               "critical": [sc.gauge_paths[i].split("/")[-1] for i in sc.crit_idx]}
except Exception as e:  # noqa: BLE001
    meta["rev_common_load"] = f"FAILED: {e!r}"
mp = out.replace(".npz", "_metadata.json")
json.dump(meta, open(mp, "w"), indent=1)
print(json.dumps({k: meta[k] for k in ("sha256", "funnel", "rev_common_load", "rev_common_shortlist_cap_2500_binds", "summary")}, indent=1))
