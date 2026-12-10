"""WP3 N-1 ablation (docs/PREREGISTRATION.md §7).

Variants (all greedy, distinct positions, selection tensor S=100 seed 1000+r):
  A    B5          E_soft + Service - 0.25 CVaR_gauges                (no N-1)
  B    B5+N1       A + 1.0 * N1_ach, N-1 scored for every candidate every step
  C    B5+N1lazy   A-surrogate top-M=50 re-ranked with the B objective
  D    B5n+N1      E_soft + Service - (1/24) CVaR_gauges + 1.0 * N1_ach
  B5n  reference for D (no N-1)
  LS   best-improvement 1-swap local search on the B objective, started from A
       (near-oracle; NOT an exact optimum)
  LSn  same on the D objective, started from B5n (additional, not preregistered)

Exhaustive oracle on reduced instances (n in {20,30,40}, k in {2,3,4}; top-n
candidates by single-camera B5 surrogate value, one per position) for the A,
B and D objectives.  Gaps are only reported against the oracle of the SAME
objective.

Held-out evaluation seed 2000+r, S=1000.  Geometric visibility proxy only.

  python3 run_n1_ablation.py --stage main oracle scaling --run-id N1-01
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import tracemalloc

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "common")))
sys.path.insert(0, HERE)
import rev_common as rc  # noqa: E402
import n1_core as nc  # noqa: E402
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "equal_budget")))
from eval_restricted import RestrictedEval  # noqa: E402

KS = [10, 15, 20, 30]
M_LAZY = 50
SCALARS = ["n_devices", "n_distinct_positions", "nominal_coverage", "expected_coverage",
           "worst_case_coverage", "cvar_outage", "expected_outage", "service_probability",
           "service_achievable", "n1_resilience", "n1_achievable"]


def objectives(Ps, sc, ach, pos_ids=None, positions=None):
    nc_ = len(sc.crit_idx)
    pid = sc.pos_ids if pos_ids is None else pos_ids
    pos = sc.positions if positions is None else positions
    mk = lambda wr, wn: nc.Objective(Ps, sc.crit_idx, ach, pid, w_risk=wr, w_n1=wn,
                                     positions=pos, min_distance=MIN_DIST)
    O = dict(A=mk(0.25, 0.0))
    Q = O["A"].Q                     # share the (S, C, G) float64 1-P array across objectives
    for key, wr, wn in (("B", 0.25, 1.0), ("D", 1.0 / nc_, 1.0), ("B5n", 1.0 / nc_, 0.0)):
        O[key] = nc.Objective(Ps[:, :1, :], sc.crit_idx, ach, pid, w_risk=wr, w_n1=wn,
                              positions=pos, min_distance=MIN_DIST)
        O[key].Q = Q
        O[key].C = Q.shape[1]
    return O


def _timed(fn):
    tracemalloc.reset_peak()
    base = tracemalloc.get_traced_memory()[0]
    t = time.time()
    out = fn()
    dt = time.time() - t
    peak = tracemalloc.get_traced_memory()[1] - base
    return out, dt, peak


def jacc(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(1, len(a | b))


CAP = 2500          # set from --cap in main(); forked workers inherit it
CONTINUITY = False
MIN_DIST = 0.0
LS_K = None            # None = local search at every K; [] = none (ORC-D7)


def load(cs, cs_id):
    sc = rc.load_scene_cs_v1(vis_export=cs, cs_id=cs_id, cap=CAP)
    return sc, rc.achievable_gauges(sc)


def continuity_sets(scene, ach):
    """CS-v1 critical gauges mapped by path (secondary continuity metric, ORC-D2)."""
    s1 = rc.load_scene_cs_v1()
    pos = {p: i for i, p in enumerate(scene.gauge_paths)}
    crit = np.array(sorted(pos[s1.gauge_paths[g]] for g in s1.crit_idx), dtype=np.int64)
    return crit, np.array([g for g in ach if g in set(crit)], dtype=np.int64)


# ---------------------------------------------------------------------------

def run_main(job):
    r, cs, cs_id, model, out, Ks = job
    ls_Ks = set(Ks) if LS_K is None else set(LS_K)
    tracemalloc.start()
    sc, ach = load(cs, cs_id)
    cfg_s, cfg_e = rc.make_config(1000 + r, 100), rc.make_config(2000 + r, 1000)
    Ps = rc.scenario_tensor(sc, cfg_s, model)
    O = objectives(Ps, sc, ach)
    cont = continuity_sets(sc, ach) if CONTINUITY else None
    Kmax = max(Ks)
    sels, rt, mem = {}, {}, {}
    for name, obj, mode in (("A", O["A"], "full"), ("B", O["B"], "full"),
                            ("C", O["B"], "lazy"), ("D", O["D"], "full"),
                            ("B5n", O["B5n"], "full")):
        (sel, steps), dt, pk = _timed(lambda: nc.greedy(obj, Kmax, mode=mode, M=M_LAZY))
        sels[name], rt[name], mem[name] = sel, steps, pk
    d = os.path.join(out, "raw", model, f"r{r}")
    os.makedirs(d, exist_ok=True)
    arrays = {}
    allres = {}
    for K in Ks:                                   # phase 1: all selections, no eval tensor
        res = {}
        for name in ("A", "B", "C", "D", "B5n"):
            s = sels[name][:K]
            res[name] = dict(sel=s, runtime_s=rt[name][min(K, len(rt[name])) - 1],
                             peak_mem_bytes=mem[name], ls_passes=None, ls_converged=None)
        for name, obj, start in (("LS", O["B"], "A"), ("LSn", O["D"], "B5n")):
            if K not in ls_Ks:            # ORC-D7: local search only at selected K / arms
                continue
            (sel, val, passes, conv), dt, pk = _timed(
                lambda: nc.swap_local_search(obj, sels[start][:K]))
            res[name] = dict(sel=sel, runtime_s=dt + res[start]["runtime_s"], ls_only_runtime_s=dt,
                             peak_mem_bytes=pk, ls_passes=passes, ls_converged=conv)
        allres[K] = res
    tracemalloc.stop()
    with _eval_slot():                             # phase 2: held-out evaluation, <= 4 tensors at once
        R = RestrictedEval(sc, cfg_e, model,
                           [v["sel"] for K_ in Ks for v in allres[K_].values()])
        for K in Ks:
            res = allres[K]
            for name, v in res.items():
                ev = R.evaluate(v["sel"], achievable_idx=ach)
                extra = {}
                if cont is not None:
                    evc = R.evaluate(v["sel"], crit_idx=cont[0], achievable_idx=cont[1])
                    extra["heldout_cs1crit"] = {k: evc[k] for k in SCALARS}
                rec = dict(**extra,
                           model=model, cs_id=cs_id, r=r, K=K, variant=name,
                           sel_seed=cfg_s.seed, eval_seed=cfg_e.seed,
                           sel_config_hash=cfg_s.hash(), eval_config_hash=cfg_e.hash(),
                           min_distance_m=MIN_DIST,
                           selected_candidate_indices=[int(x) for x in v["sel"]],
                           selected_pose_indices=[int(x) for x in sc.idx[v["sel"]]],
                           positions=sc.positions[v["sel"]].round(6).tolist(),
                           yaws=sc.yaws[v["sel"]].round(6).tolist(),
                           jaccard_vs_B5=jacc(v["sel"], res["A"]["sel"]),
                           J_sel={k: O[k].value(v["sel"]) for k in ("A", "B", "D", "B5n")},
                           terms_sel=O["B"].terms(v["sel"]),
                           heldout={k: ev[k] for k in SCALARS},
                           **{k: v[k] for k in v if k != "sel"},
                           p_source="visibility_proxy")
                with open(os.path.join(d, f"K{K}_{name}.json"), "w") as f:
                    json.dump(rec, f, indent=1, default=float)
                arrays[f"K{K}_{name}_coverage"] = ev["per_scenario_coverage"].astype(np.float32)
                arrays[f"K{K}_{name}_outage"] = ev["per_scenario_outage"].astype(np.int16)
        del R
    np.savez_compressed(os.path.join(d, "per_scenario.npz"), **arrays)
    return dict(stage="main", r=r, greedy_len={k: len(v) for k, v in sels.items()})


EVAL_SLOTS = 4
SLOT_DIR = os.path.join(HERE, "runs", ".eval_slots")


class _eval_slot:
    """Cross-process semaphore (flock on one of EVAL_SLOTS files): at most
    EVAL_SLOTS held-out tensors (~0.75 GB each on CS-v2) exist at once, across
    concurrently running invocations of this script."""

    def __enter__(self):
        import fcntl
        self.f = None
        if os.environ.get("REV_NO_EVAL_LOCK"):    # restricted eval is small; lock optional
            return self
        os.makedirs(SLOT_DIR, exist_ok=True)
        while True:
            for i in range(EVAL_SLOTS):
                f = open(os.path.join(SLOT_DIR, f"slot{i}.lock"), "w")
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self.f = f
                    return self
                except OSError:
                    f.close()
            time.sleep(2)

    def __exit__(self, *exc):
        import fcntl
        if self.f is None:
            return
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def reduced_pool(obj_A, sc, n):
    t = obj_A.terms_add([], np.arange(obj_A.C), need_n1=False)
    v = obj_A.combine(t, w_n1=0.0)
    order = np.argsort(-v, kind="stable")
    seen, pool = set(), []
    for i in order:
        p = sc.pos_ids[i]
        if p in seen:
            continue
        seen.add(p)
        pool.append(int(i))
        if len(pool) == n:
            break
    return np.array(sorted(pool))


def run_oracle(job):
    r, cs, cs_id, model, out, ns, ks = job
    sc, ach = load(cs, cs_id)
    Ps = rc.scenario_tensor(sc, rc.make_config(1000 + r, 100), model)
    O = objectives(Ps, sc, ach)
    rows = []
    for n in ns:
        pool = reduced_pool(O["A"], sc, n)
        for k in ks:
            orc = {}
            for key in ("A", "B", "D"):
                t = time.time()
                s, v, ne = nc.exhaustive_oracle(O[key], pool, k, batch=1000)
                orc[key] = dict(sel=s, J=v, n_sets=ne, runtime_s=time.time() - t)
            gre = {}
            for name, key, mode in (("A", "A", "full"), ("B", "B", "full"), ("C", "B", "lazy"),
                                    ("D", "D", "full")):
                s, _ = nc.greedy(O[key], k, mode=mode, M=M_LAZY, pool=pool)
                gre[name] = dict(sel=s, J_own=O[key].value(s), objective=key)
            s, v, p, c = nc.swap_local_search(O["B"], gre["A"]["sel"], pool=pool)
            gre["LS"] = dict(sel=s, J_own=v, objective="B")
            for name, g in gre.items():
                key = g["objective"]
                rows.append(dict(
                    r=r, n=n, k=k, variant=name, objective=key, J=g["J_own"],
                    J_oracle=orc[key]["J"], gap=orc[key]["J"] - g["J_own"],
                    rel_gap=(orc[key]["J"] - g["J_own"]) / max(1e-12, abs(orc[key]["J"])),
                    optimal=bool(orc[key]["J"] - g["J_own"] <= 1e-9),
                    jaccard_vs_oracle=jacc(g["sel"], orc[key]["sel"]),
                    oracle_n_sets=orc[key]["n_sets"], oracle_runtime_s=orc[key]["runtime_s"],
                    oracle_n1_ach=O["B"].terms(orc[key]["sel"])["n1_ach"] if k >= 2 else 0.0,
                    variant_n1_ach=O["B"].terms(g["sel"])["n1_ach"] if len(g["sel"]) >= 2 else 0.0,
                    # A scored on B's objective, flagged: A does not optimize it
                    J_A_on_B=O["B"].value(gre["A"]["sel"]) if name == "A" else None,
                    gap_A_on_B_not_its_objective=(orc["B"]["J"] - O["B"].value(gre["A"]["sel"]))
                    if name == "A" else None,
                    oracle_B_equals_oracle_A=bool(abs(orc["B"]["J"] - O["B"].value(orc["A"]["sel"])) <= 1e-9),
                ))
    d = os.path.join(out, "oracle")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"oracle_r{r}.json"), "w") as f:
        json.dump(rows, f, indent=1, default=float)
    return dict(stage="oracle", r=r, n_rows=len(rows))


def run_scaling(job):
    cs, cs_id, model, out, counts, K, rep_seed = job
    tracemalloc.start()
    sc, ach = load(cs, cs_id)
    Ps_full = rc.scenario_tensor(sc, rc.make_config(1000, 100), model)
    rows = []
    for n in counts:
        if n >= sc.n_cand:
            sub = np.arange(sc.n_cand)
        else:
            sub = np.sort(np.random.default_rng([4242, n]).choice(sc.n_cand, n, replace=False))
        O = objectives(Ps_full[:, sub, :], sc, ach, pos_ids=sc.pos_ids[sub],
                       positions=sc.positions[sub])
        sels = {}
        for name, key, mode in (("A", "A", "full"), ("B", "B", "full"), ("C", "B", "lazy"),
                                ("D", "D", "full")):
            (s, _), dt, pk = _timed(lambda: nc.greedy(O[key], K, mode=mode, M=M_LAZY))
            sels[name] = s
            rows.append(dict(n_cand=int(len(sub)), K=K, variant=name, runtime_s=dt,
                             peak_mem_MB=pk / 2 ** 20, n_selected=len(s)))
        (res, dt, pk) = _timed(lambda: nc.swap_local_search(O["B"], sels["A"]))
        rows.append(dict(n_cand=int(len(sub)), K=K, variant="LS(only)", runtime_s=dt,
                         peak_mem_MB=pk / 2 ** 20, n_selected=len(res[0]), ls_passes=res[2]))
    tracemalloc.stop()
    d = os.path.join(out, "scaling")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"scaling_K{K}.json"), "w") as f:
        json.dump(rows, f, indent=1)
    return dict(stage="scaling", K=K, rows=len(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", nargs="+", default=["main", "oracle", "scaling"])
    ap.add_argument("--cs", default=rc.VIS_EXPORT)
    ap.add_argument("--cs-id", default="CS-v1")
    ap.add_argument("--model", default="corrected")
    ap.add_argument("--reps", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--K", type=int, nargs="+", default=KS)
    ap.add_argument("--oracle-n", type=int, nargs="+", default=[20, 30, 40])
    ap.add_argument("--oracle-k", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--scaling-counts", type=int, nargs="+", default=[250, 500, 1000, 2130])
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--cap", default="2500", help="shortlist cap; 'none' for CS-v2")
    ap.add_argument("--continuity", action="store_true")
    ap.add_argument("--ls-K", nargs="*", type=int, default=None,
                    help="K values at which LS/LSn run (default all; empty = none) -- ORC-D7")
    ap.add_argument("--min-distance", type=float, default=0.0,
                    help="minimum separation between selected positions (m), ORC-D4")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    a = ap.parse_args()
    global CAP, CONTINUITY, MIN_DIST, LS_K
    LS_K = a.ls_K
    MIN_DIST = float(a.min_distance)
    CAP = None if a.cap.lower() == "none" else int(a.cap)
    CONTINUITY = a.continuity
    out = os.path.join(a.out, a.run_id)
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite {out}")
    os.makedirs(out)
    stamp = rc.run_stamp(
        run_id=a.run_id, wp="WP3 N-1 ablation", stages=a.stage, cs_id=a.cs_id, cs_path=a.cs,
        shortlist_cap=CAP, continuity=CONTINUITY, min_distance_m=MIN_DIST, ls_K=a.ls_K,
        cs_sha256=rc.sha256_file(a.cs), model=a.model, reps=a.reps, K=a.K, M_lazy=M_LAZY,
        oracle_n=a.oracle_n, oracle_k=a.oracle_k, scaling_counts=a.scaling_counts,
        sel_config_hashes={r: rc.make_config(1000 + r, 100).hash() for r in a.reps},
        eval_config_hashes={r: rc.make_config(2000 + r, 1000).hash() for r in a.reps},
        weights=dict(A="w_exp=1,w_serv=1,w_risk=0.25,w_n1=0", B="w_risk=0.25,w_n1=1 (achievable)",
                     C="B objective on top-50 of A surrogate", D="w_risk=1/24,w_n1=1",
                     B5n="w_risk=1/24,w_n1=0"),
        sha256=dict(rev_common=rc.sha256_file(rc.__file__), n1_core=rc.sha256_file(nc.__file__),
                    this_script=rc.sha256_file(os.path.abspath(__file__))))
    with open(os.path.join(out, "run_stamp.json"), "w") as f:
        json.dump(stamp, f, indent=1, default=str)
    jobs = []
    if "scaling" in a.stage:
        jobs += [("scaling", (a.cs, a.cs_id, a.model, out, a.scaling_counts, 15, 0))]
    if "main" in a.stage:
        jobs += [("main", (r, a.cs, a.cs_id, a.model, out, a.K)) for r in a.reps]
    if "oracle" in a.stage:
        jobs += [("oracle", (r, a.cs, a.cs_id, a.model, out, a.oracle_n, a.oracle_k)) for r in a.reps]
    t0 = time.time()
    fn = dict(main=run_main, oracle=run_oracle, scaling=run_scaling)
    with mp.get_context("fork").Pool(a.jobs) as pool:
        res = list(pool.starmap(_dispatch, [(s, j) for s, j in jobs]))
    stamp["results"] = res
    stamp["wall_s"] = time.time() - t0
    with open(os.path.join(out, "run_stamp.json"), "w") as f:
        json.dump(stamp, f, indent=1, default=str)
    print(json.dumps(dict(run_id=a.run_id, out=out, wall_s=stamp["wall_s"])))


def _dispatch(stage, job):
    return dict(main=run_main, oracle=run_oracle, scaling=run_scaling)[stage](job)


if __name__ == "__main__":
    main()
