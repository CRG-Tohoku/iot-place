"""ORC-D14 (PREREGISTRATION.md): envelope-threshold sensitivity of the resolution-aware headline result.

Same protocol as run_px.py / PX02-CSv3 (CS-v3, d = 0.10 m, selection seeds 1000+r with S=100, held-out seeds 2000+r
with S=1000), restricted to ExpectedGreedy (B3) and K in {10, 15, 30}, for a grid of envelope thresholds:
  H=480 : d0 in {12.13, 17.47, 24.26} px x theta0 in {25, 35, 45} deg
  H=1080: d0 = 17.47 px x theta0 in {25, 35, 45} deg
Both arms (selected on V, selected on the variant's V_px) are scored on the variant's V_px over the V critical set
(all 28 V-reachable gauges). (17.47, 35) at each H reproduces PX02-CSv3 (check).
Imports rev_common / baselines / build_vpx (never edits them). Writes experiments/px_sensitivity/runs/<id>/
(the shipped copy of PX03-thr is in results/px_sensitivity/PX03-thr/, without the rebuildable vpx/ matrices).

    python3 run_px_thresholds.py --run-id PX03-thr --jobs 4
"""
import argparse
import json
import os
import sys
import time
from dataclasses import replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
sys.path.insert(0, os.path.join(HERE, "..", "n1_ablation"))
import rev_common as rc  # noqa: E402
import baselines as bl  # noqa: E402
import build_vpx as bv  # noqa: E402

CS_ID = "CS-v3"
CS_PATH = bv.CS[CS_ID]
MIN_DIST = 0.10
D0 = (12.129359193240337, 17.46627723826608, 24.258718386480673)
VARIANTS = [(480, d, a) for d in D0 for a in (25.0, 35.0, 45.0)] + [(1080, D0[1], a) for a in (25.0, 35.0, 45.0)]
KS = [10, 15, 30]
M = "B3"
S_SEL, S_EVAL = 100, 1000
SCAL = ["expected_coverage", "cvar_outage", "nominal_coverage"]


def vname(v):
    H, d, a = v
    return f"H{H}_d{d:.2f}_a{a:.0f}"


def build_variants(out):
    os.makedirs(os.path.join(out, "vpx"), exist_ok=True)
    info = {}
    for v in VARIANTS:
        H, d, a = v
        o, V, keep, px, ang = bv.build(CS_ID, CS_PATH, H, dict(min_case_px=d, max_angle_deg=a))
        fn = os.path.join(out, "vpx", vname(v) + ".npz")
        np.savez_compressed(fn, **o)
        fn = os.path.relpath(fn, rc.REPO)
        vis = V >= rc.TAU
        info[vname(v)] = dict(H=H, d0=d, theta0=a, file=fn,
                              frac_pairs_kept=float((o["V"] >= rc.TAU).sum() / vis.sum()),
                              reachable_Vpx=int((o["V"] >= rc.TAU).any(0).sum()),
                              reachable_V=int(vis.any(0).sum()))
        print(vname(v), info[vname(v)]["frac_pairs_kept"], info[vname(v)]["reachable_Vpx"], flush=True)
    return info


def run_job(job):
    from run_n1_ablation import _eval_slot
    r, out, info = job
    t0 = time.time()
    bl.set_min_distance(MIN_DIST)
    cfg_s = rc.make_config(rc.SEL_SEED_BASE + r, S_SEL)
    cfg_e = rc.make_config(rc.EVAL_SEED_BASE + r, S_EVAL)
    plain = rc.load_scene_cs_v1(CS_PATH, CS_ID, cap=None)
    row_of = {int(p): i for i, p in enumerate(plain.idx)}
    Ps = rc.scenario_tensor(plain, cfg_s, "corrected")
    sel_v = {K: [int(i) for i in bl.select(M, K, plain, Ps, seed=r)] for K in KS}
    del Ps
    crit_v = set(int(g) for g in plain.crit_idx)
    recs = []
    for name, vi in info.items():
        vs = rc.load_scene_cs_v1(os.path.join(rc.REPO, vi["file"]), f"{CS_ID}-{name}", cap=None)
        Psx = rc.scenario_tensor(vs, cfg_s, "corrected")
        sel_px = {K: [row_of[int(vs.idx[i])] for i in bl.select(M, K, vs, Psx, seed=r)] for K in KS}
        del Psx
        cross = replace(plain, V=vs.V_full[plain.idx], V_full=vs.V_full, crit=vs.crit, crit_idx=vs.crit_idx,
                        cs_id=f"{CS_ID}-{name}-cross")
        ach = [g for g in rc.achievable_gauges(cross) if g in crit_v]
        with _eval_slot():
            Pe = rc.scenario_tensor_chunked(cross, cfg_e, "corrected", chunk=100)
            for K in KS:
                for arm, s in (("sel_on_Vpx", sel_px[K]), ("sel_on_V", sel_v[K])):
                    ev = rc.evaluate(Pe, s, cross, crit_idx=plain.crit_idx, achievable_idx=ach)
                    recs.append(dict(variant=name, H=vi["H"], d0=vi["d0"], theta0=vi["theta0"], r=r, K=K, arm=arm,
                                     method=M, n_crit_V=int(len(plain.crit_idx)),
                                     selected_pose_indices=[int(plain.idx[i]) for i in s],
                                     **{k: float(ev[k]) for k in SCAL}))
            del Pe
    d = os.path.join(out, "raw")
    os.makedirs(d, exist_ok=True)
    json.dump(recs, open(os.path.join(d, f"r{r}.json"), "w"))
    return dict(r=r, seconds=time.time() - t0, n=len(recs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--reps", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    out = os.path.join(HERE, "runs", a.run_id)
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite {out}")
    os.makedirs(out)
    info = build_variants(out)
    stamp = rc.run_stamp(run_id=a.run_id, wp="ORC-D14 envelope-threshold sensitivity",
                         script=os.path.relpath(__file__, rc.REPO), cs=dict(path=os.path.relpath(CS_PATH, rc.REPO), sha256=rc.sha256_file(CS_PATH)),
                         variants=info, method=M, K=KS, reps=a.reps, S_sel=S_SEL, S_eval=S_EVAL, min_distance=MIN_DIST,
                         model="corrected", uncertainty=dict(rc.NOMINAL_UNCERTAINTY),
                         sha256=dict(rev_common=rc.sha256_file(rc.__file__), baselines=rc.sha256_file(bl.__file__),
                                     preregistration=rc.sha256_file(os.path.join(rc.REPO, "docs",
                                                                                 "PREREGISTRATION.md")),
                                     this_script=rc.sha256_file(os.path.abspath(__file__))))
    json.dump(stamp, open(os.path.join(out, "run_stamp.json"), "w"), indent=1, default=str)
    jobs = [(r, out, info) for r in a.reps]
    t0 = time.time()
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.jobs) as pool:
        res = []
        for x in pool.imap_unordered(run_job, jobs):
            print(json.dumps(x), flush=True)
            res.append(x)
    stamp["timing"] = sorted(res, key=lambda x: x["r"])
    stamp["wall_s"] = time.time() - t0
    json.dump(stamp, open(os.path.join(out, "run_stamp.json"), "w"), indent=1, default=str)
    print("done", stamp["wall_s"])


if __name__ == "__main__":
    main()
