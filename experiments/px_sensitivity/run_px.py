"""ORC-P1 runner (PREREGISTRATION.md §9): equal-budget comparison under the resolution-aware visibility matrix V_px.

Per (candidate set, replication r):
  * plain scene  : rc.load_scene_cs_v1(plain export, cap=None)         -> selections "on V"  (arm iii)
  * V_px scene   : rc.load_scene_cs_v1(vpx/<cs>_H<H>..., cap=None)    -> selections "on V_px" (arm ii);
                   shortlist and critical set recomputed on V_px
  * cross scene  : the plain scene's candidates with V replaced by V_px and the V_px critical set. Every V_px-shortlist
                   pose is in the plain shortlist (V_px <= V), so BOTH arms are evaluated on ONE held-out tensor per
                   (cs, H, r). The scenario generator's zone labels depend on the candidate positions, so evaluating on
                   the V_px scene's own (smaller) candidate set would change the draws; the common tensor keeps arms
                   ii and iii paired (same scenarios, same zones).
  * plain tensor : the plain scene's held-out tensor (V), for the "coverage under V" reference of the same plans.
Seeds: selection 1000+r (S=100), held-out 2000+r (S=1000), corrected model; baselines.select(m, K, scene, P, seed=r);
min separation 0.10 m on CS-v2 (ORC-D4), 0 on CS-v1 (as preregistered for CS-v1).

Imports rev_common / baselines (never edits them). Uses the shared cross-process eval-slot semaphore of
n1_ablation/run_n1_ablation.py (<= 4 held-out tensors at once across workers).

    python3 run_px.py --run-id PX01 --jobs 4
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

CS = {"CS-v3": dict(path=str(rc.paths.CS_V3),
                    min_distance=0.10),
      # CS-v2 is superseded and not distributed; set IOTPLACE_CS_V2 to a local copy to use it.
      "CS-v2": dict(path=os.environ.get("IOTPLACE_CS_V2", str(rc.paths.DATA / "cs_v2" / "visibility_export_cs_v2.npz")),
                    min_distance=0.10),
      "CS-v1": dict(path=rc.VIS_EXPORT, min_distance=0.0)}
HEIGHTS = (480, 1080)
METHODS = ["B0", "B1", "B3", "B4", "B5", "B5n"]
KS = [10, 15, 20, 30]
S_SEL, S_EVAL = 100, 1000
SCAL = ["n_devices", "n_distinct_positions", "nominal_coverage", "expected_coverage", "worst_case_coverage",
        "cvar_outage", "expected_outage", "service_probability", "service_achievable", "n1_resilience",
        "n1_achievable", "n_achievable"]


def sc(m):
    return {k: (int(m[k]) if isinstance(m[k], (int, np.integer)) else float(m[k])) for k in SCAL}


def vpx_path(cs_id, H):
    return os.path.join(str(rc.paths.VPX_DIR), f"{cs_id}_H{H}_visibility_export.npz")


def run_job(job):
    from run_n1_ablation import _eval_slot
    cs_id, r, out = job
    t0 = time.time()
    bl.set_min_distance(CS[cs_id]["min_distance"])
    model = "corrected"
    cfg_s = rc.make_config(rc.SEL_SEED_BASE + r, S_SEL)
    cfg_e = rc.make_config(rc.EVAL_SEED_BASE + r, S_EVAL)
    plain = rc.load_scene_cs_v1(CS[cs_id]["path"], cs_id, cap=None)
    row_of = {int(p): i for i, p in enumerate(plain.idx)}
    # arm iii selections (on V); independent of H
    Ps = rc.scenario_tensor(plain, cfg_s, model)
    sel_v = {(m, K): [int(i) for i in bl.select(m, K, plain, Ps, seed=r)] for K in KS for m in METHODS}
    del Ps
    # arm ii selections (on V_px), per H
    vsc, sel_px = {}, {}
    for H in HEIGHTS:
        vs = rc.load_scene_cs_v1(vpx_path(cs_id, H), f"{cs_id}-px{H}", cap=None)
        vsc[H] = vs
        Psx = rc.scenario_tensor(vs, cfg_s, model)
        for K in KS:
            for m in METHODS:
                s = [int(i) for i in bl.select(m, K, vs, Psx, seed=r)]
                sel_px[(H, m, K)] = [row_of[int(vs.idx[i])] for i in s]     # -> plain/cross candidate rows
        del Psx
    recs = []
    ach_v = rc.achievable_gauges(plain)
    with _eval_slot():
        Pe = rc.scenario_tensor_chunked(plain, cfg_e, model, chunk=100)
        evV = {}
        for (m, K), s in sel_v.items():
            evV[(m, K)] = sc(rc.evaluate(Pe, s, plain, achievable_idx=ach_v))
        del Pe
        for H in HEIGHTS:
            vs = vsc[H]
            cross = replace(plain, V=vs.V_full[plain.idx], V_full=vs.V_full, crit=vs.crit, crit_idx=vs.crit_idx,
                            cs_id=f"{cs_id}-px{H}-cross")
            ach = rc.achievable_gauges(cross)
            Pe = rc.scenario_tensor_chunked(cross, cfg_e, model, chunk=100)
            for K in KS:
                for m in METHODS:
                    for arm, s in (("sel_on_Vpx", sel_px[(H, m, K)]), ("sel_on_V", sel_v[(m, K)])):
                        ev = sc(rc.evaluate(Pe, s, cross, achievable_idx=ach))
                        # same plan, V_px, but scored over the V critical set (what fraction of the gauges the
                        # geometric planner targets survives the filter)
                        evc = sc(rc.evaluate(Pe, s, cross, crit_idx=plain.crit_idx,
                                             achievable_idx=[g for g in ach if g in set(plain.crit_idx)]))
                        Vp, Vx = plain.V[s], cross.V[s]
                        recs.append(dict(
                            cs_id=cs_id, H=H, r=r, K=K, method=m, method_name=bl.METHOD_NAMES[m], arm=arm,
                            min_distance_m=CS[cs_id]["min_distance"], model=model,
                            sel_seed=cfg_s.seed, eval_seed=cfg_e.seed, sel_config_hash=cfg_s.hash(),
                            eval_config_hash=cfg_e.hash(),
                            selected_pose_indices=[int(plain.idx[i]) for i in s],
                            n_crit_Vpx=int(len(cross.crit_idx)), n_crit_V=int(len(plain.crit_idx)),
                            gauges_covered_nominal_V=int((Vp >= rc.TAU).any(0).sum()),
                            gauges_covered_nominal_Vpx=int((Vx >= rc.TAU).any(0).sum()),
                            pairs_V=int((Vp >= rc.TAU).sum()), pairs_Vpx=int((Vx >= rc.TAU).sum()),
                            heldout_Vpx=ev, heldout_Vpx_on_Vcrit=evc,
                            heldout_V=evV[(m, K)] if arm == "sel_on_V" else None,
                            p_source="visibility_proxy + bench_envelope_filter",
                            note="sensitivity analysis; envelope from one bench gauge; not readability validation"))
            del Pe
    d = os.path.join(out, "raw", cs_id)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"r{r}.json"), "w") as f:
        json.dump(recs, f)
    return dict(cs_id=cs_id, r=r, seconds=time.time() - t0, n=len(recs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--cs", nargs="+", default=["CS-v3", "CS-v1"])   # CS-v2 superseded (D19)
    ap.add_argument("--reps", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    out = os.path.join(HERE, "runs", a.run_id)
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite {out}")
    os.makedirs(out)
    stamp = rc.run_stamp(run_id=a.run_id, wp="ORC-P1 px sensitivity", script=os.path.relpath(__file__, rc.REPO),
                         cs={k: dict(v, sha256=rc.sha256_file(v["path"])) for k, v in CS.items() if k in a.cs},
                         vpx={f"{c}_H{H}": rc.sha256_file(vpx_path(c, H)) for c in a.cs for H in HEIGHTS},
                         heights=HEIGHTS, methods=METHODS, K=KS, reps=a.reps, S_sel=S_SEL, S_eval=S_EVAL,
                         model="corrected", uncertainty=dict(rc.NOMINAL_UNCERTAINTY),
                         sha256=dict(rev_common=rc.sha256_file(rc.__file__), baselines=rc.sha256_file(bl.__file__),
                                     preregistration=rc.sha256_file(os.path.join(rc.REPO, "docs",
                                                                                 "PREREGISTRATION.md")),
                                     this_script=rc.sha256_file(os.path.abspath(__file__))))
    json.dump(stamp, open(os.path.join(out, "run_stamp.json"), "w"), indent=1, default=str)
    jobs = [(c, r, out) for c in a.cs for r in a.reps]
    t0 = time.time()
    if a.jobs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(a.jobs) as pool:
            res = []
            for x in pool.imap_unordered(run_job, jobs):
                print(json.dumps(x), flush=True); res.append(x)
    else:
        res = [run_job(j) for j in jobs]
    stamp["timing"] = sorted(res, key=lambda x: (x["cs_id"], x["r"]))
    stamp["wall_s"] = time.time() - t0
    json.dump(stamp, open(os.path.join(out, "run_stamp.json"), "w"), indent=1, default=str)
    print("done", stamp["wall_s"])


if __name__ == "__main__":
    main()
