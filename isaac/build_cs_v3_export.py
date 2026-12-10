"""Assemble a CS-v3 export (ORC-D5) and its analysis, for one standoff value s.

It writes ``visibility_export_cs_v3[_s<s>].npz``, which has the same keys as
the CS-v1 and CS-v2 exports, together with ``_metadata.json`` and the
analysis json. Poses whose origin check failed (``standoff_blocked``) are
dropped from the export, and their reason code is kept in
``cs_v3_s<s>_dropped.npz``.

At s = 0 it is checked that the result equals CS-v2 in every array and byte.
For the primary s = 0.03 run, it is checked that a rerun is bit-identical."""
import argparse
import hashlib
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
ap.add_argument("--s", required=True)
ap.add_argument("--suffix", default="", help="e.g. _samepart (ORC-D6 sensitivity)")
a = ap.parse_args()
R = ip.WORK
D = f"{R}/cs_v3"
tag0 = f"cs_v3_s{a.s}"
tag = tag0 + a.suffix
P = np.load(f"{D}/{tag0}_poses.npz"); C = np.load(f"{D}/{tag}_counts.npz")
assert np.array_equal(C["positions"], P["positions"]) and (C["counts"] >= 0).all()
st = C["status"]; ok = st < 2
v2 = np.load(f"{R}/cs_v2/visibility_export_cs_v2.npz")
V = (C["counts"][ok].astype(np.float32) / np.float32(int(C["n_ray_points"]))).astype(np.float32)
pos = P["positions"][ok].astype(np.float64); yaws = P["yaws"][ok].astype(np.float64)
up, pid = np.unique(pos, axis=0, return_inverse=True)
name = (f"visibility_export_cs_v3{a.suffix}.npz" if a.s == "0.03" else f"visibility_export_cs_v3_s{a.s}{a.suffix}.npz")
out = f"{D}/{name}"
np.savez_compressed(out, V=V, positions=pos, yaws=yaws, gauge_paths=v2["gauge_paths"],
                    pos_ids=pid.ravel().astype(np.int64), unique_positions=up, mask=P["mask"][ok].astype(bool))
np.savez_compressed(f"{D}/{tag}_dropped.npz", pose_index=np.flatnonzero(~ok), positions=P["positions"][~ok],
                    yaws=P["yaws"][~ok], mount_paths=P["mount_paths"][~ok], reason=np.where(st[~ok] == 3, "through_own_mount", "standoff_blocked"))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()  # noqa: E731
res = {"s_m": float(a.s), "export": out, "sha256": sha(out), "counts_sha256": sha(f"{D}/{tag}_counts.npz"),
       "poses_sha256": sha(f"{D}/{tag0}_poses.npz"), "policy_sha256": sl.policy_sha256(),
       "funnel": {**json.load(open(f"{D}/{tag0}_gen.json")), "poses_raycast": int(len(st)),
                  "standoff_blocked_dropped": int((st == 2).sum()), "through_own_mount_dropped": int((st == 3).sum()), "grazing_probe_used": int((st == 1).sum()),
                  "normal_sign_flipped_(-n)": int((C["nsign"] == -1).sum()), "poses_in_export": int(ok.sum()),
                  "unique_positions": int(len(up))}}
if a.s == "0":
    res["s0_control"] = {k: bool(np.array_equal(np.load(out)[k], v2[k])) for k in v2.files}
    res["s0_control"]["file_sha256_equal_cs_v2"] = res["sha256"] == sha(f"{R}/cs_v2/visibility_export_cs_v2.npz")
if a.s == "0.03" and os.path.exists(f"{D}/{tag}_counts_rerun.npz"):  # rerun file per suffix
    rr = np.load(f"{D}/{tag}_counts_rerun.npz")
    res["rerun_bit_identical"] = {k: bool(np.array_equal(rr[k], C[k])) for k in ("counts", "origins", "status", "nsign")}
# analysis
paths = [str(g) for g in v2["gauge_paths"]]; names = [p.split("/")[-1] for p in paths]
read = V >= sl.TAU
valid = read.any(0); crit = np.flatnonzero(valid)
rows = sl.support_table(pos, V, paths)
res["readable_pairs"] = int(read.sum()); res["poses_reading_any"] = int(read.any(1).sum())
res["shortlisted_positions"] = int(len(np.unique(pid.ravel()[read.any(1)])))
res["valid_gauges"] = int(valid.sum()); res["invalid"] = [names[j] for j in np.flatnonzero(~valid)]
res["ceiling"] = {f"d{d}cm": sl.n1_ceiling(rows, crit, f"has2_d{d}cm")["n_n1_protectable"] for d in (0, 5, 10, 25)}
res["ceiling_over_CS-v1_24"] = {f"d{d}cm": sl.n1_ceiling(rows, np.flatnonzero((np.load(ip.CS_V1)['V'] >= .5).any(0)), f"has2_d{d}cm")["n_n1_protectable"] for d in (0, 10)}
res["support_per_gauge"] = {names[j]: [rows[j][f"count_d{d}cm"] for d in (0, 5, 10, 25)] for j in range(len(names))}
geo = sl.load_geometry(); org = C["origins"][ok]
strict = {}
for lab, dmax, amax in (("euclid<=2.0", 2.0, 180), ("euclid<=2.0,off-normal<=60", 2.0, 60), ("euclid<=1.5,off-normal<=45", 1.5, 45)):
    Vs = V.copy()
    for j in range(len(names)):
        v = org - geo["display_centers"][j]; dist = np.linalg.norm(v, axis=1)
        ang = np.degrees(np.arccos(np.clip((v @ geo["dial_normals"][j]) / np.maximum(dist, 1e-9), -1, 1)))
        Vs[~((dist <= dmax) & (ang <= amax)), j] = 0
    rs = sl.support_table(pos, Vs, paths)
    strict[lab] = {"ceiling_d10": f'{sl.n1_ceiling(rs, crit, "has2_d10cm")["n_n1_protectable"]}/{len(crit)}',
                   "fail": sl.n1_ceiling(rs, crit, "has2_d10cm")["single_or_zero"],
                   "MyGauge20_d10": rs[20]["count_d10cm"], "MyGauge21_d10": rs[21]["count_d10cm"]}
res["strict_view"] = strict
res["MyGauge20"] = rows[20]; res["MyGauge21"] = rows[21]
mp = out.replace(".npz", "_metadata.json")
meta = {"candidate_set": "CS-v3" + a.suffix + ("" if a.s == "0.03" else f" (sensitivity s={a.s})"),
        "status": "pending independent audit (ORC-D5)", "definition": "PREREGISTRATION §9 ORC-D5 + WP4-i",
        "seed": 20261128, "per_mesh_samples": 12, "band": list(sl.H0), "yaws": "0..340 step 20, pitch 0",
        "dial_points": f"{R}/geometry/gauge_ray_points_seed42.npz",
        "ray_rule": "util.is_gauge_readable_ray, origin = sidecar 'origins'", "positions_semantics": "mount surface point",
        **res}
try:
    sys.path.insert(0, os.path.join(REPO, "experiments", "common"))
    import rev_common  # noqa: E402
    meta["git_commit"] = rev_common.git_commit()
    sc = rev_common.load_scene_cs_v1(vis_export=out, cs_id="CS-v3", cap=None)
    meta["rev_common_load"] = {"n_cand": int(sc.n_cand), "n_critical": int(len(sc.crit_idx))}
except Exception as e:  # noqa: BLE001
    meta["rev_common_load"] = f"FAILED {e!r}"
json.dump(meta, open(mp, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print(json.dumps({k: meta[k] for k in ("sha256", "funnel", "valid_gauges", "readable_pairs", "ceiling", "strict_view", "rev_common_load")
                  + tuple(k for k in ("s0_control", "rerun_bit_identical") if k in meta)}, indent=1, default=str))
print("MyGauge20", meta["support_per_gauge"]["MyGauge20"], "MyGauge21", meta["support_per_gauge"]["MyGauge21"])
