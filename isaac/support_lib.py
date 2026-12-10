"""Support / ceiling analysis for WP4 (plain python3 + numpy).

A pose *supports* gauge g if V >= tau.  A *supporting position* is a mount
point with >= 1 supporting pose.  Distinctness at separation d is reported two
ways (MOUNTING_POLICY.md section 5):

* ``count_d``  -- size of a greedy maximal d-separated subset (lower bound on
  the max packing; exact for the 0 / 1 / >=2 distinction);
* ``has2_d``   -- exact: max pairwise distance >= d.

The mount-policy predicates (S1 on-assembly, S2 keep-out, height band) use the
geometry dumped by ``dump_gauge_assemblies.py``.
"""
from __future__ import annotations

import hashlib
import json
import os
import isaac_paths as ip  # noqa: E402  repository-relative paths (env-overridable)

import numpy as np

TAU = 0.5
SEPARATIONS_M = (0.0, 0.05, 0.10, 0.25)
OPERATIVE_D = 0.10
KEEPOUT_M = 0.05
ON_MESH_TOL_M = 0.002
H0 = (21.8, 22.2)
HWIDE = (21.43, 23.23)
GEOM = ip.work("geometry/gauge_assemblies.npz")
HERE = os.path.dirname(os.path.abspath(__file__))
POLICY_PATH = os.path.join(HERE, "MOUNTING_POLICY.md")


def policy_sha256():
    with open(POLICY_PATH, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_geometry(path=GEOM):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


# ---------------------------------------------------------------------------
# point-triangle distance (Ericson, Real-Time Collision Detection 5.1.5)
# ---------------------------------------------------------------------------

def _closest_on_tris(p, a, b, c):
    """p (3,), a/b/c (T,3) -> squared distances (T,)."""
    ab, ac, ap = b - a, c - a, p - a
    d1 = (ab * ap).sum(1); d2 = (ac * ap).sum(1)
    bp = p - b; d3 = (ab * bp).sum(1); d4 = (ac * bp).sum(1)
    cp = p - c; d5 = (ab * cp).sum(1); d6 = (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4; vb = d5 * d2 - d1 * d6; vc = d1 * d4 - d3 * d2
    q = np.empty_like(a)
    done = np.zeros(len(a), bool)

    def put(m, val):
        nonlocal done
        m = m & ~done
        q[m] = val[m] if val.ndim == 2 else val
        done |= m

    put((d1 <= 0) & (d2 <= 0), a)
    put((d3 >= 0) & (d4 <= d3), b)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = d1 / (d1 - d3)
        put((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + v[:, None] * ab)
        put((d6 >= 0) & (d5 <= d6), c)
        w = d2 / (d2 - d6)
        put((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + w[:, None] * ac)
        w2 = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), b + w2[:, None] * (c - b))
        den = 1.0 / (va + vb + vc)
        vv = vb * den; ww = vc * den
        put(np.ones(len(a), bool), a + ab * vv[:, None] + ac * ww[:, None])
    q = np.nan_to_num(q, nan=1e9)
    return ((q - p) ** 2).sum(1)


def mount_flags(points, geo=None, keepout=KEEPOUT_M, tol=ON_MESH_TOL_M):
    """For each point: on_assembly (S1 violated), in_keepout (S2 violated),
    nearest-assembly distance (m, NaN if > 0.25 m from every AABB) and gauge id."""
    geo = geo or load_geometry()
    P = np.asarray(points, dtype=np.float64)
    mn, mx = geo["aabb_min"], geo["aabb_max"]
    tris, tg = geo["triangles"], geo["triangle_gauge"]
    n = len(P)
    on = np.zeros(n, bool); ko = np.zeros(n, bool)
    dist = np.full(n, np.nan); gid = np.full(n, -1)
    for g in range(len(mn)):
        lo, hi = mn[g] - keepout, mx[g] + keepout
        ko |= np.all((P >= lo) & (P <= hi), axis=1)
        lo2, hi2 = mn[g] - 0.25, mx[g] + 0.25
        cand = np.flatnonzero(np.all((P >= lo2) & (P <= hi2), axis=1))
        if not len(cand):
            continue
        T = tris[tg == g]
        a, b, c = T[:, 0], T[:, 1], T[:, 2]
        for i in cand:
            dd = float(np.sqrt(_closest_on_tris(P[i], a, b, c).min()))
            if np.isnan(dist[i]) or dd < dist[i]:
                dist[i] = dd; gid[i] = g
    on = np.nan_to_num(dist, nan=1e9) <= tol
    return {"on_assembly": on, "in_keepout": ko | on, "assembly_dist": dist, "assembly_gauge": gid}


def admissible_mask(points, flags, band=H0, s1=True, s2=True):
    z = np.asarray(points)[:, 2]
    m = (z >= band[0]) & (z <= band[1])
    if s1:
        m &= ~flags["on_assembly"]
    if s2:
        m &= ~flags["in_keepout"]
    return m


# ---------------------------------------------------------------------------
# support counting
# ---------------------------------------------------------------------------

def greedy_separated(P, d):
    """Greedy maximal d-separated subset size (points sorted lexicographically
    for determinism)."""
    if len(P) == 0:
        return 0
    if d <= 0:
        return len(np.unique(P, axis=0))
    P = P[np.lexsort(P.T[::-1])]
    keep = []
    for p in P:
        if not keep or np.min(np.linalg.norm(np.asarray(keep) - p, axis=1)) >= d:
            keep.append(p)
    return len(keep)


def max_pairwise(P):
    if len(P) < 2:
        return 0.0
    P = np.unique(P, axis=0)
    if len(P) < 2:
        return 0.0
    if len(P) > 3000:  # far-point heuristic is exact enough as a lower bound; use hull-free sweep
        best = 0.0
        for i in range(0, len(P), 500):
            D = np.linalg.norm(P[i:i + 500, None] - P[None], axis=2)
            best = max(best, float(D.max()))
        return best
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    return float(D.max())


def support_table(positions, V, gauge_paths, tau=TAU, mask=None, seps=SEPARATIONS_M):
    """Per-gauge support rows.  ``mask`` (n_poses,) restricts admissible poses."""
    positions = np.asarray(positions, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    if mask is not None:
        positions, V = positions[mask], V[mask]
    rows = []
    for j, g in enumerate(gauge_paths):
        sup = V[:, j] >= tau
        P = np.unique(positions[sup], axis=0) if sup.any() else np.zeros((0, 3))
        r = {"gauge": str(g).split("/")[-1], "gauge_index": j,
             "n_support_poses": int(sup.sum()), "n_support_positions": int(len(P)),
             "max_V": float(V[:, j].max()) if len(V) else 0.0,
             "support_diameter_m": max_pairwise(P)}
        for d in seps:
            r[f"count_d{int(round(d * 100))}cm"] = greedy_separated(P, d)
            r[f"has2_d{int(round(d * 100))}cm"] = bool(r["support_diameter_m"] >= d and len(P) >= 2) if d > 0 else bool(len(P) >= 2)
        rows.append(r)
    return rows


def n1_ceiling(rows, crit_idx, d_key="has2_d10cm"):
    """Number of critical gauges that *can* be N-1 protected (>= 2 distinct
    supporting positions at separation d), out of |critical|."""
    crit_idx = set(int(i) for i in crit_idx)
    ok = [r for r in rows if r["gauge_index"] in crit_idx and r[d_key]]
    reach = [r for r in rows if r["gauge_index"] in crit_idx and r["n_support_positions"] >= 1]
    return {"n_critical": len(crit_idx), "n_reachable_of_critical": len(reach),
            "n_n1_protectable": len(ok),
            "single_or_zero": [r["gauge"] for r in rows if r["gauge_index"] in crit_idx and not r[d_key]]}


def write_csv(rows, path):
    import csv
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def dump_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
