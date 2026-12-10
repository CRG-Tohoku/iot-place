"""ORC-D10: does any placement attain non-zero achievable N-1 below K = 20?

Stages (docs/PREREGISTRATION.md §9, ORC-D10):

  export  (plain python3 + numpy)   write the CS-v3 coverage matrices to milp_input.npz
  milp    (needs scipy >= 1.9)      K* (V >= tau) and K_LB (V > 0) minimum double covers,
                                    both separation arms, exact MILP (HiGHS)
  plan    (plain python3 + numpy)   N-1-first plan: MILP double cover filled to K by
                                    ExpectedGreedy; held-out evaluation, paired with
                                    ExpectedGreedy; 10 replications
  report  (plain python3 + numpy)   summary.json / summary.md

Geometric visibility proxy only (p_source = visibility_proxy).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "out")
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..", "src")))
import paths  # noqa: E402
CS_PATH = str(paths.CS_V3)
CS_SHA = "5af86ca415e31207dcbc1c9c09f889e77f1bec7168dcdde7204859fff60ba7e8"
ARMS = {"d0": 0.0, "d10": 0.10}
KS = (10, 15)
TAU = 0.5


def _common():
    sys.path.insert(0, os.path.join(EXP, "common"))
    sys.path.insert(0, os.path.join(EXP, "equal_budget"))
    import rev_common as rc
    return rc


# ---------------------------------------------------------------------------
def stage_export():
    rc = _common()
    assert rc.sha256_file(CS_PATH) == CS_SHA, "CS-v3 hash mismatch"
    sc = rc.load_scene_cs_v1(vis_export=CS_PATH, cs_id="CS-v3", cap=None)
    Vc = sc.V[:, sc.crit_idx]
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(
        os.path.join(OUT, "milp_input.npz"),
        cover_tau=(Vc >= TAU), cover_pos=(Vc > 0), pos_ids=sc.pos_ids,
        positions=sc.positions, crit_idx=sc.crit_idx, cs_sha256=CS_SHA)
    print(f"export: {Vc.shape[0]} candidates x {Vc.shape[1]} critical gauges; "
          f"{len(np.unique(sc.pos_ids))} positions")


# ---------------------------------------------------------------------------
def _position_conflicts(pos_xyz, d):
    """Pairs of distinct positions closer than d (grid hashing)."""
    if d <= 0:
        return np.zeros((0, 2), dtype=np.int64)
    cell = np.floor(pos_xyz / d).astype(np.int64)
    buckets = {}
    for i, c in enumerate(map(tuple, cell)):
        buckets.setdefault(c, []).append(i)
    pairs = []
    offs = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    for c, members in buckets.items():
        for o in offs:
            nb = buckets.get((c[0] + o[0], c[1] + o[1], c[2] + o[2]))
            if not nb:
                continue
            for i in members:
                for j in nb:
                    if j > i and np.linalg.norm(pos_xyz[i] - pos_xyz[j]) < d:
                        pairs.append((i, j))
    return np.array(pairs, dtype=np.int64).reshape(-1, 2)


def min_double_cover(cover, pos_ids, positions, d, time_limit=600.0):
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csr_matrix, vstack

    useful = cover.any(axis=1)
    cand = np.flatnonzero(useful)
    C = cover[cand].astype(np.float64)                       # (n, G)
    n, G = C.shape
    upos, pinv = np.unique(pos_ids[cand], return_inverse=True)
    P = len(upos)
    # position coordinates (all candidates at one position share it)
    pxyz = np.zeros((P, 3))
    pxyz[pinv] = positions[cand]
    A_pos = csr_matrix((np.ones(n), (pinv, np.arange(n))), shape=(P, n))
    rows = [csr_matrix(C.T)]
    lo = [np.full(G, 2.0)]
    hi = [np.full(G, np.inf)]
    rows.append(A_pos)
    lo.append(np.zeros(P))
    hi.append(np.ones(P))
    pairs = _position_conflicts(pxyz, d)
    if len(pairs):
        conf = A_pos[pairs[:, 0]] + A_pos[pairs[:, 1]]
        rows.append(conf)
        lo.append(np.zeros(len(pairs)))
        hi.append(np.ones(len(pairs)))
    A = vstack(rows).tocsr()
    t = time.time()
    res = milp(c=np.ones(n), constraints=LinearConstraint(A, np.concatenate(lo), np.concatenate(hi)),
               integrality=np.ones(n), bounds=Bounds(0, 1),
               options=dict(time_limit=time_limit, disp=False, mip_rel_gap=0.0))
    dt = time.time() - t
    out = dict(status=int(res.status), message=str(res.message), runtime_s=dt,
               n_vars=n, n_positions=P, n_conflict_pairs=int(len(pairs)),
               gauges_double_coverable=int((C.sum(axis=0) >= 2).sum()))
    if res.x is not None:
        sel = cand[np.flatnonzero(res.x > 0.5)]
        out.update(K=int(len(sel)), selection=[int(i) for i in sel],
                   dual_bound=float(getattr(res, "mip_dual_bound", np.nan)),
                   mip_gap=float(getattr(res, "mip_gap", np.nan)))
    return out


def verify(cover, pos_ids, positions, sel, d):
    sel = np.asarray(sel, dtype=np.int64)
    counts = cover[sel].sum(axis=0)
    ok_cover = bool((counts >= 2).all())
    ok_pos = len(np.unique(pos_ids[sel])) == len(sel)
    ok_sep = True
    if d > 0:
        X = positions[sel]
        D = np.linalg.norm(X[:, None] - X[None], axis=2) + np.eye(len(sel)) * 1e9
        ok_sep = bool(D.min() >= d - 1e-12)
    return dict(min_views=int(counts.min()), double_cover=ok_cover,
                distinct_positions=ok_pos, separation_ok=ok_sep)


def stage_milp(time_limit):
    z = np.load(os.path.join(OUT, "milp_input.npz"))
    res = {}
    for arm, d in ARMS.items():
        for key, name in (("cover_tau", "Kstar"), ("cover_pos", "K_LB")):
            r = min_double_cover(z[key], z["pos_ids"], z["positions"], d, time_limit)
            if "selection" in r:
                r["verify"] = verify(z[key], z["pos_ids"], z["positions"], r["selection"], d)
            res[f"{name}_{arm}"] = r
            print(arm, name, {k: v for k, v in r.items() if k != "selection"}, flush=True)
    import scipy
    res["_meta"] = dict(scipy=scipy.__version__, time_limit_s=time_limit, cs_sha256=CS_SHA)
    with open(os.path.join(OUT, "milp_results.json"), "w") as f:
        json.dump(res, f, indent=1)


# ---------------------------------------------------------------------------
def _eg_fill(scene, P_sel, k, start, min_distance, chunk=512):
    """ExpectedGreedy (baselines._scenario_greedy, mode 'expected') started from `start`."""
    import baselines as bl
    from selection_core import _PositionBlocker
    bl.set_min_distance(min_distance)
    P = P_sel[:, :, scene.crit_idx].astype(np.float32)
    S, C, G = P.shape
    blocker = _PositionBlocker(bl._Ctx(scene), C)
    miss = np.ones((S, G), dtype=np.float32)
    sel = []
    for i in start:
        assert blocker.available[i], "MILP start violates the position constraints"
        sel.append(int(i))
        miss = miss * (1.0 - P[:, i, :])
        blocker.take(i)
    while len(sel) < k and blocker.any_left():
        avail = np.flatnonzero(blocker.available)
        best_val, best_i = None, None
        for a in range(0, len(avail), chunk):
            cand = avail[a:a + chunk]
            pg = 1.0 - miss[:, None, :] * (1.0 - P[:, cand, :])
            val = (pg >= bl.TARGET).mean(axis=2).mean(axis=0) + 1e-6 * pg.mean(axis=(0, 2))
            j = int(np.argmax(val))
            if best_val is None or val[j] > best_val:
                best_val, best_i = float(val[j]), int(cand[j])
        sel.append(best_i)
        miss = miss * (1.0 - P[:, best_i, :])
        blocker.take(best_i)
    return sel


def _job(args):
    r, arm = args
    rc = _common()
    import baselines as bl
    from eval_restricted import RestrictedEval
    d = ARMS[arm]
    milp_res = json.load(open(os.path.join(OUT, "milp_results.json")))
    start = milp_res[f"Kstar_{arm}"].get("selection")
    Kstar = milp_res[f"Kstar_{arm}"].get("K", 10**9)
    sc = rc.load_scene_cs_v1(vis_export=CS_PATH, cs_id="CS-v3", cap=None)
    ach = rc.achievable_gauges(sc)
    cfg_s, cfg_e = rc.make_config(1000 + r, 100), rc.make_config(2000 + r, 1000)
    Ps = rc.scenario_tensor(sc, cfg_s, "corrected")
    bl.set_min_distance(d)
    sels = {}
    for K in KS:
        sels[("B3", K)] = bl.select("B3", K, sc, Ps)
        if K >= Kstar:
            sels[("N1F", K)] = _eg_fill(sc, Ps, K, start, d)
    del Ps
    R = RestrictedEval(sc, cfg_e, "corrected", list(sels.values()))
    rows = []
    for (m, K), s in sels.items():
        met = R.evaluate(s, achievable_idx=ach)
        met = {k: v for k, v in met.items() if not k.startswith("per_scenario")}
        met.update(method=m, K=K, r=r, arm=arm, selection=[int(i) for i in s])
        rows.append(met)
    d_out = os.path.join(OUT, "raw", arm)
    os.makedirs(d_out, exist_ok=True)
    with open(os.path.join(d_out, f"r{r}.json"), "w") as f:
        json.dump(rows, f, indent=1, default=float)
    return r, arm


def stage_plan(reps, procs):
    import multiprocessing as mp
    jobs = [(r, arm) for arm in ARMS for r in reps]
    with mp.get_context("fork").Pool(procs) as pool:
        for r, arm in pool.imap_unordered(_job, jobs):
            print("done", arm, r, flush=True)


# ---------------------------------------------------------------------------
def stage_report():
    rc = _common()
    milp_res = json.load(open(os.path.join(OUT, "milp_results.json")))
    summ = dict(milp={k: {kk: vv for kk, vv in v.items() if kk != "selection"}
                      for k, v in milp_res.items()}, plan={})
    for arm in ARMS:
        d = os.path.join(OUT, "raw", arm)
        if not os.path.isdir(d):
            continue
        rows = [x for f in sorted(os.listdir(d)) for x in json.load(open(os.path.join(d, f)))]
        for K in KS:
            by = {m: {x["r"]: x for x in rows if x["method"] == m and x["K"] == K}
                  for m in ("B3", "N1F")}
            if not by["N1F"]:
                continue
            reps = sorted(set(by["B3"]) & set(by["N1F"]))
            ent = dict(n_reps=len(reps))
            for metric, hib in (("expected_coverage", True), ("cvar_outage", False),
                                ("n1_achievable", True), ("service_probability", True),
                                ("worst_case_coverage", True)):
                a = np.array([by["N1F"][r][metric] for r in reps])
                b = np.array([by["B3"][r][metric] for r in reps])
                m1, l1, h1 = rc.mean_ci(a)
                m0, l0, h0 = rc.mean_ci(b)
                md, ld, hd = rc.mean_ci(a - b)
                ent[metric] = dict(N1F=[m1, l1, h1], B3=[m0, l0, h0], diff=[md, ld, hd],
                                   cls=rc.classify(a - b, higher_is_better=hib))
            summ["plan"][f"{arm}_K{K}"] = ent
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summ, f, indent=1, default=float)
    print(json.dumps(summ, indent=1, default=float)[:4000])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["export", "milp", "plan", "report"])
    ap.add_argument("--time-limit", type=float, default=600.0)
    ap.add_argument("--reps", type=int, nargs="*", default=list(range(10)))
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    {"export": stage_export, "milp": lambda: stage_milp(a.time_limit),
     "plan": lambda: stage_plan(a.reps, a.procs), "report": stage_report}[a.stage]()
