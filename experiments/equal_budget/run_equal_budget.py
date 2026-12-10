"""WP1 equal-budget comparison (docs/PREREGISTRATION.md §3-5).

Raw-output runner.  For every replication r it builds the selection tensor
(seed 1000+r, S=100) and the held-out evaluation tensor (seed 2000+r, S=1000)
once, then reuses them across every K and method.

Outputs (never overwritten; one run-id directory per invocation):

  <out>/<run_id>/run_stamp.json
  <out>/<run_id>/raw/<model>/r<r>/K<K>_<method>.json   metrics + selection
  <out>/<run_id>/raw/<model>/r<r>/per_scenario.npz     per-scenario coverage/outage

All numbers are GEOMETRIC VISIBILITY under the uncertainty model
(p_source = visibility_proxy), not reading accuracy.

Usage:
  python3 run_equal_budget.py --model corrected
  python3 run_equal_budget.py --cs ../../data/cs_v3/visibility_export_cs_v3.npz --cs-id CS-v3 --cap none --min-distance 0.10
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COMMON = os.path.abspath(os.path.join(HERE, "..", "common"))
sys.path.insert(0, COMMON)
sys.path.insert(0, HERE)
import rev_common as rc  # noqa: E402
import baselines as bl  # noqa: E402

DEFAULT_K = [9, 10, 12, 15, 20, 30]
DEFAULT_METHODS = ["B0", "B1", "B2", "B3", "B4", "B5", "B5n", "B6", "RND"]
S_SEL, S_EVAL = 100, 1000
SCALARS = ["n_devices", "n_distinct_positions", "nominal_coverage", "expected_coverage",
           "worst_case_coverage", "cvar_outage", "expected_outage", "service_probability",
           "service_achievable", "n1_resilience", "n1_achievable", "n_achievable"]


def _scalars(m):
    return {k: (float(m[k]) if not isinstance(m[k], (int, np.integer)) else int(m[k]))
            for k in SCALARS}


def continuity_sets(scene, ach):
    """CS-v1 critical gauges, mapped by path into this scene's gauge order
    (secondary continuity metric, PREREGISTRATION §9 ORC-D2)."""
    s1 = rc.load_scene_cs_v1()
    pos = {p: i for i, p in enumerate(scene.gauge_paths)}
    crit = np.array(sorted(pos[s1.gauge_paths[g]] for g in s1.crit_idx), dtype=np.int64)
    return crit, np.array([g for g in ach if g in set(crit)], dtype=np.int64)


def run_rep(job):
    sys.path.insert(0, os.path.join(HERE, "..", "n1_ablation"))
    from run_n1_ablation import _eval_slot     # shared cross-process <=4 eval-tensor limit
    with _eval_slot():
        return _run_rep(job)


def _run_rep(job):
    """Phase 1: all selections on the selection tensor.  Phase 2: held-out
    evaluation on a tensor restricted to the union of selected columns
    (eval_restricted.RestrictedEval; bit-identical to the full tensor)."""
    from eval_restricted import RestrictedEval
    model, r, Ks, methods, cs_path, cs_id, raw_root, cap, cont = job
    t0 = time.time()
    scene = rc.load_scene_cs_v1(vis_export=cs_path, cs_id=cs_id, cap=cap)
    ach = rc.achievable_gauges(scene)
    cont_crit, cont_ach = continuity_sets(scene, ach) if cont else (None, None)
    cfg_sel = rc.make_config(rc.SEL_SEED_BASE + r, S_SEL)
    cfg_eval = rc.make_config(rc.EVAL_SEED_BASE + r, S_EVAL)
    Ps = rc.scenario_tensor(scene, cfg_sel, model)
    d = os.path.join(raw_root, model, f"r{r}")
    os.makedirs(d, exist_ok=True)
    picks = {}
    for K in Ks:
        for m in methods:
            ts = time.time()
            sel = [int(i) for i in bl.select(m, K, scene, Ps, seed=r)]
            picks[(K, m)] = (sel, time.time() - ts)
    t_sel = time.time() - t0
    R = RestrictedEval(scene, cfg_eval, model, [v[0] for v in picks.values()])
    arrays = {}
    for (K, m), (sel, dt) in picks.items():
        ev = R.evaluate(sel, achievable_idx=ach)
        ins = rc.evaluate(Ps, sel, scene, achievable_idx=ach)
        extra = {}
        if cont:
            evc = R.evaluate(sel, crit_idx=cont_crit, achievable_idx=cont_ach)
            extra["heldout_cs1crit"] = _scalars(evc)
        rec = dict(
            model=model, cs_id=cs_id, r=r, K=K, method=m,
            method_name=bl.METHOD_NAMES[m], sel_seed=cfg_sel.seed,
            eval_seed=cfg_eval.seed, sel_config_hash=cfg_sel.hash(),
            eval_config_hash=cfg_eval.hash(), runtime_s=dt,
            min_distance_m=bl.MIN_DISTANCE,
            selected_candidate_indices=sel,
            selected_pose_indices=[int(x) for x in scene.idx[sel]],
            selected_pos_ids=[int(x) for x in scene.pos_ids[sel]],
            positions=scene.positions[sel].round(6).tolist(),
            yaws=scene.yaws[sel].round(6).tolist(),
            heldout=_scalars(ev), insample=_scalars(ins), **extra,
            p_source="visibility_proxy",
            note="geometric visibility under the uncertainty model; not reading accuracy",
        )
        with open(os.path.join(d, f"K{K}_{m}.json"), "w") as f:
            json.dump(rec, f, indent=1)
        arrays[f"K{K}_{m}_coverage"] = ev["per_scenario_coverage"].astype(np.float32)
        arrays[f"K{K}_{m}_outage"] = ev["per_scenario_outage"].astype(np.int16)
    np.savez_compressed(os.path.join(d, "per_scenario.npz"), **arrays)
    return dict(model=model, r=r, selection_s=t_sel, total_s=time.time() - t0,
                n_eval_columns=int(len(R.cols)),
                sel_config_hash=cfg_sel.hash(), eval_config_hash=cfg_eval.hash())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cs", default=rc.VIS_EXPORT, help="visibility_export.npz path")
    ap.add_argument("--cs-id", default="CS-v1")
    ap.add_argument("--model", choices=["corrected", "as_submitted"], action="append")
    ap.add_argument("--reps", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--K", type=int, nargs="+", default=DEFAULT_K)
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--cap", default="2500", help="shortlist cap; 'none' for no cap (CS-v2)")
    ap.add_argument("--min-distance", type=float, default=0.0,
                    help="baselines.set_min_distance(d) for every method (ORC-D4)")
    ap.add_argument("--continuity", action="store_true",
                    help="also evaluate on the 24 CS-v1 critical gauges (secondary)")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    a = ap.parse_args(argv)
    models = a.model or ["corrected"]
    cap = None if a.cap.lower() == "none" else int(a.cap)
    bl.set_min_distance(a.min_distance)    # forked workers inherit the module global
    run_id = a.run_id or time.strftime("EB-%Y%m%d-%H%M%S")
    run_dir = os.path.join(a.out, run_id)
    if os.path.exists(run_dir):
        raise SystemExit(f"refusing to overwrite {run_dir}")
    raw = os.path.join(run_dir, "raw")
    os.makedirs(raw)
    stamp = rc.run_stamp(
        run_id=run_id, wp="WP1 equal budget", script=os.path.relpath(__file__, rc.REPO),
        cs_id=a.cs_id, cs_path=a.cs, shortlist_cap=cap, continuity=a.continuity,
        min_distance_m=a.min_distance, cs_sha256=rc.sha256_file(a.cs), models=models,
        reps=a.reps, K=a.K, methods=a.methods, S_sel=S_SEL, S_eval=S_EVAL,
        sel_seeds={r: rc.SEL_SEED_BASE + r for r in a.reps},
        eval_seeds={r: rc.EVAL_SEED_BASE + r for r in a.reps},
        sel_config_hashes={r: rc.make_config(rc.SEL_SEED_BASE + r, S_SEL).hash() for r in a.reps},
        eval_config_hashes={r: rc.make_config(rc.EVAL_SEED_BASE + r, S_EVAL).hash() for r in a.reps},
        uncertainty=dict(rc.NOMINAL_UNCERTAINTY), tau=rc.TAU, cvar_alpha=rc.CVAR_ALPHA,
        rnd_seed="default_rng([7, r, K])",
        sha256=dict(rev_common=rc.sha256_file(rc.__file__),
                    baselines=rc.sha256_file(bl.__file__),
                    preregistration=rc.sha256_file(os.path.join(rc.REPO, "docs", "PREREGISTRATION.md")),
                    this_script=rc.sha256_file(os.path.abspath(__file__))),
    )
    with open(os.path.join(run_dir, "run_stamp.json"), "w") as f:
        json.dump(stamp, f, indent=1, default=str)
    jobs = [(m, r, a.K, a.methods, a.cs, a.cs_id, raw, cap, a.continuity)
            for m in models for r in a.reps]
    t0 = time.time()
    if a.jobs > 1:
        with mp.get_context("fork").Pool(a.jobs) as pool:
            res = list(pool.imap_unordered(run_rep, jobs))
    else:
        res = [run_rep(j) for j in jobs]
    stamp["timing"] = sorted(res, key=lambda x: (x["model"], x["r"]))
    stamp["wall_s"] = time.time() - t0
    with open(os.path.join(run_dir, "run_stamp.json"), "w") as f:
        json.dump(stamp, f, indent=1, default=str)
    print(json.dumps(dict(run_id=run_id, run_dir=run_dir, wall_s=stamp["wall_s"])))


if __name__ == "__main__":
    main()
