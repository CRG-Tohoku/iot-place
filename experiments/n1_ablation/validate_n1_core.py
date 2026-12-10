"""Validation of n1_core against the shared code and brute force (WP3).

Checks
 1. greedy(w_n1=0) reproduces baselines.select('B5') and ('B5n') exactly (r=0, K=30).
 2. incremental N-1 (achievable and unrestricted) == brute force on random and
    structured sets, for every added candidate.
 3. value_batch == value on random sets; exhaustive_oracle == python loop on a tiny instance.
 4. greedy prefix property: greedy(K=15) == greedy(K=30)[:15] (full, w_n1=1).
 5. N-1 of final sets agrees with rev_common.evaluate on the held-out tensor.
"""
import itertools
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "common")))
sys.path.insert(0, HERE)
import rev_common as rc  # noqa: E402
import baselines as bl  # noqa: E402
import n1_core as nc  # noqa: E402


def main():
    t0 = time.time()
    ok_all = True
    sc = rc.load_scene_cs_v1()
    ach = rc.achievable_gauges(sc)
    Ps = rc.scenario_tensor(sc, rc.make_config(1000, 100), "corrected")
    rng = np.random.default_rng(12345)

    # 1. identity with shared B5/B5n
    for m, wr in (("B5", 0.25), ("B5n", 1.0 / len(sc.crit_idx))):
        ref = bl.select(m, 30, sc, Ps)
        obj = nc.Objective(Ps, sc.crit_idx, ach, sc.pos_ids, w_risk=wr, w_n1=0.0)
        mine, _ = nc.greedy(obj, 30)
        ok = list(ref) == list(mine)
        ok_all &= ok
        print(f"[1] greedy(w_n1=0) == {m}: {ok}")

    # 2. incremental N-1 vs brute force
    obj = nc.Objective(Ps, sc.crit_idx, ach, sc.pos_ids, w_risk=0.25, w_n1=1.0)
    crit_cols = sc.crit_idx
    b3 = bl.select("B3", 30, sc, Ps)
    n_chk, n_bad, n_pos = 0, 0, 0
    cases = [list(rng.choice(sc.n_cand, size=s, replace=False)) for s in (1, 2, 5, 12)]
    cases += [b3[:k] for k in (10, 20, 25, 29)]
    for S in cases:
        cand = rng.choice(sc.n_cand, size=60, replace=False)
        t = obj.terms_add(S, cand, need_n1=True, n1_unrestricted=True)
        for j, x in enumerate(cand):
            bf_a = nc.n1_bruteforce(Ps, S + [int(x)], ach)
            bf_u = nc.n1_bruteforce(Ps, S + [int(x)], crit_cols)
            n_chk += 1
            n_pos += bf_a > 0
            if abs(bf_a - t["n1_ach"][j]) > 1e-12 or abs(bf_u - t["n1_all"][j]) > 1e-12:
                n_bad += 1
    ok = n_bad == 0
    ok_all &= ok
    print(f"[2] incremental N-1 vs brute force: {n_chk} checks, {n_pos} with N1_ach>0, {n_bad} mismatches -> {ok}")

    # 3. value_batch / oracle
    sets = np.array([rng.choice(sc.n_cand, size=4, replace=False) for _ in range(50)])
    sets = np.array([s for s in sets if len(set(sc.pos_ids[s])) == 4])
    vb = nc.value_batch(obj, sets)
    vs = np.array([obj.value(list(s)) for s in sets])
    ok = np.allclose(vb, vs, atol=1e-9)
    ok_all &= ok
    print(f"[3a] value_batch == value on {len(sets)} sets: {ok} (max |d| {np.abs(vb-vs).max():.2e})")
    pool = b3[:10]
    bs, bv, ne = nc.exhaustive_oracle(obj, pool, 3)
    best = max((obj.value(list(c)), list(c)) for c in itertools.combinations(pool, 3)
               if len(set(sc.pos_ids[list(c)])) == 3)
    ok = abs(best[0] - bv) < 1e-9
    ok_all &= ok
    print(f"[3b] oracle == python loop (n=10,k=3): {ok} ({bv:.6f} vs {best[0]:.6f}, {ne} sets)")
    # big-k sanity: B3 prefix k=29 + candidates; N-1 nonzero example
    print(f"     N1_ach(B3@30 on S_sel) = {nc.n1_bruteforce(Ps, b3, ach):.3f}")

    # 4. prefix property
    g30, _ = nc.greedy(obj, 30)
    g15, _ = nc.greedy(obj, 15)
    ok = g30[:15] == g15
    ok_all &= ok
    print(f"[4] greedy prefix property (full, w_n1=1): {ok}")

    # 5. agreement with rev_common.evaluate (held-out)
    Pe = rc.scenario_tensor_chunked(sc, rc.make_config(2000, 1000), "corrected")
    for name, S in (("B3@30", b3), ("B5+N1@30", g30)):
        ev = rc.evaluate(Pe, S, sc, achievable_idx=ach)
        mine = nc.n1_bruteforce(Pe, S, ach)
        o2 = nc.Objective(Pe, sc.crit_idx, ach, sc.pos_ids, w_n1=1.0)
        inc = o2.terms(S)["n1_ach"]
        ok = abs(ev["n1_achievable"] - mine) < 1e-12 and abs(inc - mine) < 1e-12
        ok_all &= ok
        print(f"[5] {name}: evaluate {ev['n1_achievable']:.4f} brute {mine:.4f} incremental {inc:.4f} -> {ok}")
    print("ALL PASS" if ok_all else "SOME FAIL", f"({time.time()-t0:.1f}s)")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
