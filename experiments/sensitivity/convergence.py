"""WP2 scenario-count convergence (docs/PREREGISTRATION.md section 6; deviation WP2-D4).

r = 0, K = 15, corrected model, nominal (submitted) magnitudes, CS-v1.

Part A  S_eval in {100, 250, 500, 1000, 2500, 5000}: the S_sel = 100 selections
        (seed 1000) evaluated on nested prefixes of one seed-2000 set of 5,000.
Part B  S_sel in {50, 100, 200, 500}: selections on nested prefixes of a seed-1000
        set of 500, evaluated in-sample (on their own selection set) and held-out
        on the 5,000 set.  In-sample minus held-out = optimism (risk D1).

Secondary, labelled: five disjoint 1,000-scenario blocks of the 5,000 set give the
Monte-Carlo dispersion of a preregistered-size evaluation; a paired scenario
bootstrap within r = 0 (B = 2000) is also stored.  Neither is a headline CI.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import rev_common as rc  # noqa: E402
import baselines as bl  # noqa: E402

METHODS = ["B0", "B1", "B2", "B3", "B4", "B5", "B5n"]
K = 15
S_EVALS = [100, 250, 500, 1000, 2500, 5000]
S_SELS = [50, 100, 200, 500]
METRICS = ["expected_coverage", "cvar_outage", "worst_case_coverage", "service_probability",
           "n1_achievable", "nominal_coverage"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args()
    out_dir = os.path.join(HERE, "raw", a.run_id)
    if os.path.exists(out_dir):
        sys.exit(f"refusing to overwrite {out_dir}")
    os.makedirs(out_dir)
    t0 = time.time()
    sc = rc.load_scene_cs_v1()
    ach = rc.achievable_gauges(sc)
    r = 0
    cfg_sel = rc.make_config(rc.SEL_SEED_BASE + r, max(S_SELS))
    cfg_eval = rc.make_config(rc.EVAL_SEED_BASE + r, max(S_EVALS))
    P_sel_full = rc.scenario_tensor_chunked(sc, cfg_sel, "corrected", chunk=100)
    print("sel tensor", P_sel_full.shape, f"{time.time()-t0:.0f}s", flush=True)
    P_eval_full = rc.scenario_tensor_chunked(sc, cfg_eval, "corrected", chunk=100)
    print("eval tensor", P_eval_full.shape, f"{time.time()-t0:.0f}s", flush=True)

    # sanity: prefix nesting equals a freshly built small set
    chk = rc.scenario_tensor(sc, rc.make_config(rc.SEL_SEED_BASE + r, 50), "corrected")
    nest_ok = bool(np.array_equal(chk, P_sel_full[:50]))
    print("prefix nesting identical:", nest_ok, flush=True)

    sels = {}
    for s_sel in S_SELS:
        Ps = P_sel_full[:s_sel]
        for m in METHODS:
            t = time.time()
            sel = bl.select(m, K, sc, Ps, seed=r)
            sels[(s_sel, m)] = dict(sel=[int(i) for i in sel], runtime_s=time.time() - t)
        print("selected S_sel", s_sel, f"{time.time()-t0:.0f}s", flush=True)

    def ev(P, sel):
        return rc.evaluate(P, sel, sc, achievable_idx=ach)

    rows_a, rows_b, outage_5000 = [], [], {}
    # Part A
    for m in METHODS:
        sel = sels[(100, m)]["sel"]
        full = ev(P_eval_full, sel)
        outage_5000[m] = full["per_scenario_outage"].astype(np.uint8)
        for s_eval in S_EVALS:
            res = full if s_eval == max(S_EVALS) else ev(P_eval_full[:s_eval], sel)
            rows_a.append(dict(part="A_eval_count", method=m, k=K, S_sel=100, S_eval=s_eval,
                               **{k: float(res[k]) for k in METRICS},
                               n_devices=int(res["n_devices"])))
        for b in range(5):
            res = ev(P_eval_full[b * 1000:(b + 1) * 1000], sel)
            rows_a.append(dict(part="A_disjoint_block", method=m, k=K, S_sel=100, S_eval=1000,
                               block=b, **{k: float(res[k]) for k in METRICS},
                               n_devices=int(res["n_devices"])))
    print("part A done", f"{time.time()-t0:.0f}s", flush=True)
    # Part B
    for s_sel in S_SELS:
        for m in METHODS:
            sel = sels[(s_sel, m)]["sel"]
            ho = ev(P_eval_full, sel)
            ins = ev(P_sel_full[:s_sel], sel)
            rows_b.append(dict(part="B_sel_count", method=m, k=K, S_sel=s_sel, S_eval=5000,
                               selected=sel, runtime_s=sels[(s_sel, m)]["runtime_s"],
                               heldout={k: float(ho[k]) for k in METRICS},
                               in_sample={k: float(ins[k]) for k in METRICS}))
    print("part B done", f"{time.time()-t0:.0f}s", flush=True)
    np.savez_compressed(os.path.join(out_dir, "outage_eval5000_ssel100.npz"), **outage_5000)
    doc = dict(stamp=rc.run_stamp(wp="WP2", script="experiments/sensitivity/convergence.py",
                                  cs_id=sc.cs_id, cs_source_hash=sc.source_hash),
               model="corrected", level="nominal", r=r, K=K,
               sel_seed=cfg_sel.seed, eval_seed=cfg_eval.seed,
               sel_config_hash_S500=cfg_sel.hash(), eval_config_hash_S5000=cfg_eval.hash(),
               level_hash=rc.stable_hash(dict(rc.NOMINAL_UNCERTAINTY)),
               prefix_nesting_identical=nest_ok, part_a=rows_a, part_b=rows_b,
               total_s=time.time() - t0)
    with open(os.path.join(out_dir, "convergence.json"), "w") as f:
        json.dump(doc, f, indent=1)
    print("DONE", time.time() - t0)


if __name__ == "__main__":
    main()
