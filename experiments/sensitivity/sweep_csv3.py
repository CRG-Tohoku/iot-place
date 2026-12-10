"""WP2 reduced replication on a large candidate set (CS-v3) -- PROVISIONAL until its audit passes.

Differences from sweep_csv2.py (which is unchanged):
* --vis-export / --cs-id select the candidate set (cap=None);
* MEMORY: the held-out tensor is never materialized for all candidates.  Scenarios
  are generated in chunks with identical draws (rc._generate_range) and each chunk
  is sliced to the union of the columns any method selected, before evaluation.
  This is exact: evaluation only reads selected columns.  It was validated against
  the full-tensor CS-v1 sweep (validate_column_restriction.py).

Earlier docstring (sweep_csv2.py):
WP2 reduced replication on CS-v2 -- PROVISIONAL (PREREGISTRATION section 9 ORC-D1..D3).

Copy of sweep.py (the CS-v1 sweep, left unchanged for provenance) with:
* scene = CS-v2 (visibility_export_cs_v2.npz, cap=None, 28 critical gauges);
* corrected model only; matched arm at every level, misspecified arm only at
  combined_low / combined_high (reduced scope);
* secondary held-out metrics on the 24 CS-v1 critical gauges (ORC-D2 continuity).

Original docstring of sweep.py follows.

WP2 sensitivity sweep (docs/PREREGISTRATION.md section 6).

Task unit = (scenario model, level, replication r).  For each task:

* matched arm      -- select on the level's selection tensor (seed 1000+r, S=100),
                      evaluate on the level's held-out tensor (seed 2000+r, S=1000);
* misspecified arm -- the selections made on the NOMINAL selection tensor of the
                      same (model, r) (phase 1), evaluated on the level's held-out
                      tensor.  Seeds are identical across arms, so arms are paired.

Methods B1, B2, B3, B4, B5, B5n at K in {10, 15, 20}, plus B0 at its own count.
In-sample metrics (selection tensor) are recorded for the matched arm (D1).

Outputs: raw/<run_id>/<model>/<level>/r<r>.json  (+ .npz per-scenario outage)
         raw/<run_id>/nominal_selections/<model>_r<r>.json
Never overwrites: a run id directory that exists is refused.

Every number is geometric visibility (p_source = visibility_proxy).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
sys.path.insert(0, HERE)
import rev_common as rc  # noqa: E402
import baselines as bl  # noqa: E402
from levels import AS_SUBMITTED_LEVELS, CORRECTED_LEVELS, LEVELS  # noqa: E402

METHODS = ["B1", "B2", "B3", "B4", "B5", "B5n"]
KS = [10, 15, 20]
S_SEL, S_EVAL = 100, 1000
SCALARS = ["n_devices", "n_distinct_positions", "nominal_coverage", "expected_coverage",
           "worst_case_coverage", "cvar_outage", "expected_outage", "service_probability",
           "service_achievable", "n1_resilience", "n1_achievable", "n_achievable"]

_SCENE = None
_ACH = None
_CRIT24 = None
_ACH24 = None
CS_V2 = os.environ.get("WP2_VIS_EXPORT", str(rc.paths.CS_V3))
CS_ID = os.environ.get("WP2_CS_ID", "CS-v3")
EVAL_CHUNK = 50
MISSPEC_LEVELS = ("combined_low", "combined_high")


def scene():
    global _SCENE, _ACH
    if _SCENE is None:
        _SCENE = rc.load_scene_cs_v1(vis_export=CS_V2, cs_id=CS_ID, cap=None)
        _ACH = rc.achievable_gauges(_SCENE)
        v1 = rc.load_scene_cs_v1()
        assert v1.gauge_paths == _SCENE.gauge_paths
        global _CRIT24, _ACH24
        _CRIT24 = np.array(sorted(set(v1.crit_idx.tolist()) & set(_SCENE.crit_idx.tolist())))
        _ACH24 = np.array([g for g in _ACH if g in set(_CRIT24.tolist())])
    return _SCENE, _ACH


def level_cfg(level, seed, n):
    return rc.make_config(seed, n, **LEVELS[level][2])


def scal(m):
    return {k: (float(m[k]) if isinstance(m[k], float) else int(m[k])) for k in SCALARS}


def select_all(sc, P_sel, r):
    out = {}
    t = time.time()
    sel = bl.select("B0", max(KS), sc, P_sel, seed=r)
    out["B0|own"] = dict(method="B0", k="own", sel=[int(i) for i in sel], runtime_s=time.time() - t)
    for k in KS:
        for m in METHODS:
            t = time.time()
            sel = bl.select(m, k, sc, P_sel, seed=r)
            out[f"{m}|{k}"] = dict(method=m, k=k, sel=[int(i) for i in sel],
                                   runtime_s=time.time() - t)
    return out


def restricted_eval_tensor(sc, cfg, model, cols):
    """Held-out tensor restricted to candidate columns ``cols`` (identical draws)."""
    from types import SimpleNamespace
    from reliability import base_probability
    from reliability_selection import build_scenario_tensor
    cols = np.asarray(cols, dtype=np.int64)
    S = int(cfg.n_scenarios)
    out = np.empty((S, len(cols), sc.n_gauges), dtype=np.float32)
    P_base, _ = base_probability(sc.V)
    for a in range(0, S, EVAL_CHUNK):
        b = min(S, a + EVAL_CHUNK)
        scen = rc._generate_range(cfg, sc, model, a, b)
        out[a:b] = build_scenario_tensor(P_base, scen, cfg)[:, cols, :]
        del scen
    view = SimpleNamespace(V=sc.V[cols], pos_ids=sc.pos_ids[cols], crit_idx=sc.crit_idx)
    return out, view, {int(c): k for k, c in enumerate(cols)}


def nominal_task(args):
    run_dir, model, r = args
    sc, _ = scene()
    path = os.path.join(run_dir, "nominal_selections", f"{model}_r{r}.json")
    if os.path.exists(path):
        return path
    cfg = level_cfg("nominal", rc.SEL_SEED_BASE + r, S_SEL)
    P_sel = rc.scenario_tensor(sc, cfg, model)
    sels = select_all(sc, P_sel, r)
    with open(path, "w") as f:
        json.dump(dict(model=model, r=r, sel_seed=cfg.seed, sel_config_hash=cfg.hash(),
                       selections=sels), f)
    return path


def level_task(args):
    run_dir, model, level, r = args
    sc, ach = scene()
    out_dir = os.path.join(run_dir, model, level)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"r{r}.json")
    if os.path.exists(path):
        return path, 0.0
    t0 = time.time()
    cfg_sel = level_cfg(level, rc.SEL_SEED_BASE + r, S_SEL)
    cfg_eval = level_cfg(level, rc.EVAL_SEED_BASE + r, S_EVAL)
    P_sel = rc.scenario_tensor(sc, cfg_sel, model)
    t_sel_tensor = time.time() - t0
    with open(os.path.join(run_dir, "nominal_selections", f"{model}_r{r}.json")) as f:
        nom = json.load(f)
    matched = select_all(sc, P_sel, r) if level != "nominal" else nom["selections"]
    cols = sorted({i for sels in (matched, nom["selections"]) for s_ in sels.values()
                   for i in s_["sel"]})
    t1 = time.time()
    P_eval, sc_eval, remap = restricted_eval_tensor(sc, cfg_eval, model, cols)
    t_eval_tensor = time.time() - t1
    rows, per_scen = [], {}
    arms = [("matched", matched)]
    if level in MISSPEC_LEVELS:
        arms.append(("misspecified", nom["selections"]))
    for arm, sels in arms:
        for key, s in sels.items():
            sel_r = [remap[i] for i in s["sel"]]
            m_eval = rc.evaluate(P_eval, sel_r, sc_eval, achievable_idx=ach)
            row = dict(arm=arm, method=s["method"], k=s["k"], selected=s["sel"],
                       selected_pos_ids=[int(p) for p in sc.pos_ids[s["sel"]]],
                       selection_runtime_s=s["runtime_s"], heldout=scal(m_eval))
            m24 = rc.evaluate(P_eval, sel_r, sc_eval, crit_idx=_CRIT24, achievable_idx=_ACH24)
            row["heldout_crit24_SECONDARY"] = scal(m24)
            per_scen[f"{arm}|{key}"] = m_eval["per_scenario_outage"].astype(np.uint8)
            if arm == "matched":
                m_in = rc.evaluate(P_sel, s["sel"], sc, achievable_idx=ach)
                row["in_sample"] = scal(m_in)
            rows.append(row)
    np.savez_compressed(path.replace(".json", "_outage.npz"), **per_scen)
    factor, value, over, off = LEVELS[level]
    doc = dict(
        stamp=rc.run_stamp(wp="WP2", script="experiments/sensitivity/sweep_csv3.py", provisional=True,
                           cs_id=sc.cs_id, cs_source_hash=sc.source_hash),
        model=model, level=level, factor=factor, value=value, switched_off=off,
        overrides={k: v for k, v in over.items()}, r=r,
        sel_seed=cfg_sel.seed, eval_seed=cfg_eval.seed, S_sel=S_SEL, S_eval=S_EVAL,
        sel_config_hash=cfg_sel.hash(), eval_config_hash=cfg_eval.hash(),
        level_hash=rc.stable_hash(dict(rc.NOMINAL_UNCERTAINTY, **over)),
        nominal_sel_seed=nom["sel_seed"], nominal_sel_config_hash=nom["sel_config_hash"],
        n_critical=int(len(sc.crit_idx)), n_achievable=int(len(ach)),
        timing=dict(sel_tensor_s=t_sel_tensor, eval_tensor_s=t_eval_tensor,
                    total_s=time.time() - t0),
        rows=rows)
    with open(path + ".tmp", "w") as f:
        json.dump(doc, f)
    os.replace(path + ".tmp", path)
    return path, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--models", default="corrected")
    ap.add_argument("--levels", default=None, help="comma list; default = all for model")
    ap.add_argument("--resume", action="store_true", help="fill missing files of an existing run id")
    a = ap.parse_args()
    run_dir = os.path.join(HERE, "raw", a.run_id)
    if os.path.exists(run_dir) and not a.resume:
        sys.exit(f"refusing to overwrite {run_dir}")
    os.makedirs(os.path.join(run_dir, "nominal_selections"), exist_ok=True)
    models = a.models.split(",")
    tasks = []
    assert models == ["corrected"], "CS-v2 scope: corrected model only"
    for model in models:
        lv = CORRECTED_LEVELS if model == "corrected" else AS_SUBMITTED_LEVELS
        if a.levels:
            lv = [x for x in a.levels.split(",") if x in lv]
        for level in lv:
            for r in range(a.reps):
                tasks.append((run_dir, model, level, r))
    meta = dict(run_id=a.run_id, cs_id=CS_ID, vis_export=CS_V2, provisional=True, misspec_levels=MISSPEC_LEVELS, argv=sys.argv, stamp=rc.run_stamp(), methods=METHODS, ks=KS,
                S_sel=S_SEL, S_eval=S_EVAL, reps=a.reps, models=models, n_tasks=len(tasks),
                levels={k: [v[0], v[1], {kk: vv for kk, vv in v[2].items()}, v[3]]
                        for k, v in LEVELS.items()},
                nominal_uncertainty=rc.NOMINAL_UNCERTAINTY,
                nominal_level_hash=rc.stable_hash(dict(rc.NOMINAL_UNCERTAINTY)))
    with open(os.path.join(run_dir, f"run_meta{'_resume' if a.resume else ''}.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)
    from multiprocessing import Pool
    t0 = time.time()
    with Pool(a.procs) as pool:
        for p in pool.imap_unordered(nominal_task, [(run_dir, m, r) for m in models
                                                    for r in range(a.reps)]):
            print("nominal", os.path.basename(p), flush=True)
        done = 0
        for p, dt in pool.imap_unordered(level_task, tasks):
            done += 1
            print(f"[{done}/{len(tasks)}] {os.path.relpath(p, run_dir)} {dt:.1f}s "
                  f"(elapsed {time.time()-t0:.0f}s)", flush=True)
    print("DONE", time.time() - t0)


if __name__ == "__main__":
    main()
