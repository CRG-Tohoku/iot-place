"""Vectorized reliability objective with an achievable-gauge N-1 term (WP3).

The objective (all terms on the SELECTION scenario tensor, critical gauges):

    J(S) = w_exp * E_soft(S) + w_serv * Service(S) - w_risk * CVaR_0.2(outage_gauges(S))
           + w_n1 * N1_ach(S)

E_soft, Service and CVaR are exactly the terms of
``reliability_selection._best_candidate_vectorized`` (the submitted B5 ranking),
re-implemented here so the N-1 term can be added to every greedy step.  With
``w_n1 = 0`` the greedy below reproduces ``select_reliability_greedy`` exactly
(checked in ``validate_n1_core.py``).

N1_ach(S) = mean over scenarios of  min_{c in S} 1[every achievable critical
gauge readable by S \\ {c}]   (0 if |S| < 2, as in reliability_selection).

Incremental form.  With q = 1 - p, miss(S) = prod_{c in S} q_c and the
leave-one-out products loo_c = prod_{c' in S, c' != c} q_c', adding a candidate
x gives  loo'_c = loo_c * q_x  (c in S)  and  loo'_x = miss(S).  A gauge is
readable iff 1 - product >= 0.5 (same comparison as rev_common.evaluate).

This is a surrogate optimizer: no approximation guarantee is claimed (the
objective has a CVaR and a min term).  Gaps are reported only against
``exhaustive_oracle`` on the same objective.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

TARGET = 0.5


class Objective:
    def __init__(self, P_sel, crit_idx, ach_idx, pos_ids, w_exp=1.0, w_serv=1.0,
                 w_risk=0.25, w_n1=0.0, alpha=0.2, weights=None, positions=None,
                 min_distance=0.0):
        P = np.asarray(P_sel, dtype=np.float64)            # (S, C, G) as the B5 ctx does
        self.S, self.C, self.G = P.shape
        self.Q = 1.0 - P
        self.crit = np.asarray(crit_idx, dtype=np.int64)
        self.ach = np.asarray(ach_idx, dtype=np.int64)
        self.pos_ids = np.asarray(pos_ids)
        # optional minimum mounting separation (PREREGISTRATION §9 ORC-D4), same
        # rule as selection_core._PositionBlocker: distance >= min_distance
        self.min_distance = float(min_distance)
        self.positions = None if positions is None else np.asarray(positions, dtype=np.float64)
        if self.min_distance > 0 and self.positions is None:
            raise ValueError("min_distance > 0 needs positions")
        w = np.zeros(self.G) if weights is None else np.asarray(weights, dtype=np.float64)
        if weights is None:
            w[self.crit] = 1.0
        self.w = w
        self.wsum = float(w.sum()) or 1.0
        self.w_exp, self.w_serv, self.w_risk, self.w_n1 = w_exp, w_serv, w_risk, w_n1
        self.alpha = alpha
        self.q = max(1, int(math.ceil(alpha * self.S)))

    # -- state ------------------------------------------------------------
    def state(self, sel):
        sel = [int(i) for i in sel]
        if not sel:
            return np.ones((self.S, self.G)), np.ones((self.S, 0, self.G)), np.ones((self.S, self.G))
        Qs = self.Q[:, sel, :]
        miss = np.prod(Qs, axis=1)
        # B5 ranks with 1 - (1 - cur) * q where cur = clip(1 - miss); keep that
        # exact floating-point path for the B5 terms so w_n1 = 0 reproduces it.
        miss_b5 = 1.0 - np.clip(1.0 - miss, 0.0, 1.0)
        k = len(sel)
        loo = np.empty((self.S, k, self.G))
        for j in range(k):
            loo[:, j, :] = np.prod(np.delete(Qs, j, axis=1), axis=1) if k > 1 else 1.0
        return miss, loo, miss_b5

    # -- per-term scoring of S + {x} for every x in cand ------------------
    def terms_add(self, sel, cand, need_n1=None, chunk=256, n1_unrestricted=False):
        """Dict of arrays (len(cand)) with every term of J(S + {x})."""
        need_n1 = (self.w_n1 != 0) if need_n1 is None else need_n1
        miss, loo, miss_b5 = self.state(sel)
        k = len(sel)
        cand = np.asarray(cand, dtype=np.int64)
        out = {key: np.empty(len(cand)) for key in
               ("expected", "service", "cvar", "n1_ach", "n1_all")}
        cr = self.crit
        ach = self.ach
        for a in range(0, len(cand), chunk):
            cc = cand[a:a + chunk]
            Qc = self.Q[:, cc, :]                               # (S, c, G)
            pg = 1.0 - miss_b5[:, None, :] * Qc
            np.clip(pg, 0.0, 1.0, out=pg)
            out["expected"][a:a + len(cc)] = (pg * self.w[None, None, :]).sum(axis=2).mean(axis=0) / self.wsum
            readable = pg >= TARGET
            cread = readable[:, :, cr]
            out["service"][a:a + len(cc)] = cread.all(axis=2).mean(axis=0)
            outage = (len(cr) - cread.sum(axis=2)).astype(np.float64)
            out["cvar"][a:a + len(cc)] = np.sort(outage, axis=0)[::-1][:self.q].mean(axis=0)
        for key, cols, do in (("n1_ach", ach, need_n1), ("n1_all", cr, n1_unrestricted)):
            out[key][:] = self._n1_add(miss, loo, cand, cols) if do else 0.0
        return out

    def _n1_add(self, miss, loo, cand, cols):
        """N-1 over gauge columns `cols` of S + {x} for every x in cand.

        Only scenarios in which S itself reads every gauge in `cols` can
        contribute (removing x must leave a working set), so the computation
        is restricted to those scenarios; the mean is still over all S.
        """
        k = loo.shape[1]
        res = np.zeros(len(cand))
        if k + 1 < 2:
            return res
        okx = ((1.0 - miss[:, cols]) >= TARGET).all(axis=1)
        sidx = np.flatnonzero(okx)
        if sidx.size == 0:
            return res
        L = loo[sidx][:, :, cols]                                   # (s, k, g)
        step = max(1, int(4e6 // (len(sidx) * k * len(cols))))
        for a in range(0, len(cand), step):
            cc = cand[a:a + step]
            Qa = self.Q[np.ix_(sidx, cc, cols)]                     # (s, c, g)
            r = (1.0 - L[:, :, None, :] * Qa[:, None, :, :]) >= TARGET
            res[a:a + len(cc)] = r.all(axis=3).all(axis=1).sum(axis=0) / self.S
        return res

    def combine(self, t, w_n1=None):
        w_n1 = self.w_n1 if w_n1 is None else w_n1
        return (self.w_exp * t["expected"] + self.w_serv * t["service"]
                - self.w_risk * t["cvar"] + w_n1 * t["n1_ach"])

    def value(self, sel, w_n1=None):
        """J(sel) (with the N-1 term weighted by w_n1)."""
        sel = [int(i) for i in sel]
        if not sel:
            return -self.w_risk * float(len(self.crit))   # empty set: E=0, service=0, outage=|crit|
        t = self.terms_add(sel[:-1], [sel[-1]], need_n1=True)
        return float(self.combine(t, w_n1)[0])

    def terms(self, sel, n1_unrestricted=True):
        sel = [int(i) for i in sel]
        t = self.terms_add(sel[:-1], [sel[-1]], need_n1=True, n1_unrestricted=n1_unrestricted)
        return {k: float(v[0]) for k, v in t.items()}


def _available(obj, sel, pool=None):
    av = np.ones(obj.C, dtype=bool) if pool is None else np.zeros(obj.C, dtype=bool)
    if pool is not None:
        av[np.asarray(pool, dtype=np.int64)] = True
    for i in sel:
        av &= obj.pos_ids != obj.pos_ids[int(i)]
        if obj.min_distance > 0:
            d = np.linalg.norm(obj.positions - obj.positions[int(i)], axis=1)
            av &= d >= obj.min_distance
    return av


def _feasible_rows(obj, idx):
    """Boolean mask of rows of idx (B, k) that are pairwise feasible."""
    k = idx.shape[1]
    pid = obj.pos_ids[idx]
    ok = np.ones(len(idx), dtype=bool)
    for a in range(k):
        for b in range(a + 1, k):
            ok &= pid[:, a] != pid[:, b]
            if obj.min_distance > 0:
                d = np.linalg.norm(obj.positions[idx[:, a]] - obj.positions[idx[:, b]], axis=1)
                ok &= d >= obj.min_distance
    return ok


def greedy(obj: Objective, k, mode="full", M=50, pool=None, trace=None):
    """Greedy on J.  mode 'full': N-1 (if w_n1 != 0) scored for every candidate
    at every step.  mode 'lazy': score all candidates with the surrogate
    (w_n1 = 0), re-rank the top-M with the full J.  Stopping rule as in
    select_reliability_greedy (stop when the best value does not improve)."""
    import time
    sel, steps = [], []
    current = obj.combine({"expected": np.zeros(1), "service": np.zeros(1),
                           "cvar": np.array([float(len(obj.crit))]),
                           "n1_ach": np.zeros(1)}, w_n1=0.0)[0]
    # B5 starts from reliability_objective(ctx, [], include_n1=False) = 0 + 0 - w_risk*cvar([|crit|]*S)
    t0 = time.time()
    while len(sel) < k:
        av = _available(obj, sel, pool)
        cand = np.flatnonzero(av)
        if cand.size == 0:
            break
        if mode == "full":
            t = obj.terms_add(sel, cand)
            vals = obj.combine(t)
        elif mode == "lazy":
            t0s = obj.terms_add(sel, cand, need_n1=False)
            sur = obj.combine(t0s, w_n1=0.0)
            top = np.argsort(-sur, kind="stable")[:M]
            # keep candidate order (ascending index) inside the top-M so ties break like argmax
            top = np.sort(top)
            cand = cand[top]
            t = obj.terms_add(sel, cand)
            vals = obj.combine(t)
        else:
            raise ValueError(mode)
        j = int(np.argmax(vals))
        if vals[j] <= current + 1e-12:
            break
        sel.append(int(cand[j]))
        current = float(vals[j])
        steps.append(time.time() - t0)
        if trace is not None:
            trace.append({key: float(v[j]) for key, v in t.items()})
    return sel, steps


def swap_local_search(obj: Objective, start, max_passes=100, pool=None):
    """Best-improvement 1-swap local search on J (all terms incl. N-1), from start."""
    sel = [int(i) for i in start]
    cur = obj.value(sel)
    passes = 0
    for passes in range(1, max_passes + 1):
        best = (cur + 1e-12, None, None)
        for pos in range(len(sel)):
            base = sel[:pos] + sel[pos + 1:]
            av = _available(obj, base, pool)
            av[sel[pos]] = False
            cand = np.flatnonzero(av)
            if cand.size == 0:
                continue
            vals = obj.combine(obj.terms_add(base, cand, need_n1=obj.w_n1 != 0))
            j = int(np.argmax(vals))
            if vals[j] > best[0]:
                best = (float(vals[j]), pos, int(cand[j]))
        if best[1] is None:
            return sel, cur, passes - 1, True
        sel[best[1]] = best[2]
        cur = best[0]
    return sel, cur, passes, False


def exhaustive_oracle(obj: Objective, pool, k, batch=4000):
    """Exact max of J over all k-subsets of `pool` with distinct pos_ids."""
    pool = np.asarray(pool, dtype=np.int64)
    best_val, best_set = -np.inf, None
    n_eval = 0
    combos = itertools.combinations(range(len(pool)), k)
    while True:
        chunk = list(itertools.islice(combos, batch))
        if not chunk:
            break
        idx = pool[np.array(chunk, dtype=np.int64)]                       # (B, k)
        idx = idx[_feasible_rows(obj, idx)]
        if len(idx) == 0:
            continue
        n_eval += len(idx)
        vals = value_batch(obj, idx)
        j = int(np.argmax(vals))
        if vals[j] > best_val + 1e-12:
            best_val, best_set = float(vals[j]), [int(x) for x in idx[j]]
    return best_set, best_val, n_eval


def value_batch(obj: Objective, idx):
    """J for a batch of sets idx (B, k)."""
    Qs = obj.Q[:, idx, :]                                                 # (S, B, k, G)
    k = idx.shape[1]
    miss = np.prod(Qs, axis=2)
    pg = np.clip(1.0 - miss, 0, 1)
    expected = (pg * obj.w).sum(axis=2).mean(axis=0) / obj.wsum
    cread = (pg >= TARGET)[:, :, obj.crit]
    service = cread.all(axis=2).mean(axis=0)
    outage = (len(obj.crit) - cread.sum(axis=2)).astype(np.float64)
    cv = np.sort(outage, axis=0)[::-1][:obj.q].mean(axis=0)
    n1 = np.zeros(idx.shape[0])
    if obj.w_n1 != 0 and k >= 2:
        ok = np.ones((obj.S, idx.shape[0]), dtype=bool)
        for j in range(k):
            rest = np.prod(np.delete(Qs[:, :, :, obj.ach], j, axis=2), axis=2)
            ok &= ((1.0 - rest) >= TARGET).all(axis=2)
        n1 = ok.mean(axis=0)
    return obj.w_exp * expected + obj.w_serv * service - obj.w_risk * cv + obj.w_n1 * n1


def n1_bruteforce(P, sel, cols):
    """Reference N-1 (rev_common.evaluate's definition) for validation."""
    sel = list(sel)
    if len(sel) < 2:
        return 0.0
    sub = np.asarray(P, dtype=np.float64)[:, sel, :][:, :, cols]
    ok = np.ones(sub.shape[0], dtype=bool)
    for c in range(len(sel)):
        rest = np.delete(sub, c, axis=1)
        ok &= ((1.0 - np.prod(1.0 - rest, axis=1)) >= TARGET).all(axis=1)
    return float(ok.mean())
