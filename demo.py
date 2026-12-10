"""Quick demonstration: one replication of the paper's equal-budget comparison.

What it runs (replication r = 0 of the primary configuration, EB05-CSv3-d10):

* candidate set CS-v3 (data/cs_v3/visibility_export_cs_v3.npz), 28 critical gauges;
* budget K = 15 cameras, minimum separation 0.10 m between selected positions;
* corrected scenario model; selection scenarios S_sel = 100 (seed 1000), held-out
  evaluation scenarios S_eval = 1000 (seed 2000), never seen by any selector;
* all nine selectors (B0 NominalGreedy ... RND RandomFeasible);
* resolution-aware check (ORC-P1, 480 px sensor): the ExpectedGreedy plan selected
  on V and scored under V^px, and an ExpectedGreedy plan selected on V^px itself.

Every number is GEOMETRIC VISIBILITY under simulated disturbances (a visibility proxy),
not gauge-reading accuracy.

    python demo.py            # S_eval = 1000, reproduces the stored r = 0 values exactly
    python demo.py --quick    # S_eval = 200, faster; numbers differ from the stored ones

Outputs: a printed table, demo_out/demo.png and demo_out/demo_results.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
for _d in ("src", "experiments/common", "experiments/equal_budget"):
    sys.path.insert(0, os.path.join(HERE, _d))
import paths  # noqa: E402
import rev_common as rc  # noqa: E402
import baselines as bl  # noqa: E402
from eval_restricted import RestrictedEval  # noqa: E402

MODEL = "corrected"
CS_ID = "CS-v3"
K = 15
MIN_DISTANCE = 0.10
S_SEL = 100
R = 0
H_PX = 480
METRICS = ["n_devices", "expected_coverage", "cvar_outage", "worst_case_coverage",
           "service_probability", "n1_achievable"]


def load_scene():
    bl.set_min_distance(MIN_DISTANCE)
    return rc.load_scene_cs_v1(vis_export=str(paths.CS_V3), cs_id=CS_ID, cap=None)


def selection_tensor(scene, r=R):
    return rc.scenario_tensor(scene, rc.make_config(rc.SEL_SEED_BASE + r, S_SEL), MODEL)


def select(scene, Ps, methods, r=R):
    out = {}
    for m in methods:
        t = time.time()
        out[m] = ([int(i) for i in bl.select(m, K, scene, Ps, seed=r)], time.time() - t)
    return out


def heldout(scene, sels, s_eval, r=R):
    """Held-out metrics, exactly as run_equal_budget.py computes them."""
    cfg = rc.make_config(rc.EVAL_SEED_BASE + r, s_eval)
    ach = rc.achievable_gauges(scene)
    ev = RestrictedEval(scene, cfg, MODEL, list(sels.values()))
    return {m: ev.evaluate(s, achievable_idx=ach) for m, s in sels.items()}


def px_check(plain, Ps, sel_b3_on_v, s_eval, r=R):
    """ExpectedGreedy under V^px (H = 480), as run_px.py computes it."""
    cfg_s = rc.make_config(rc.SEL_SEED_BASE + r, S_SEL)
    cfg_e = rc.make_config(rc.EVAL_SEED_BASE + r, s_eval)
    vpx_file = os.path.join(str(paths.VPX_DIR), f"{CS_ID}_H{H_PX}_visibility_export.npz")
    vs = rc.load_scene_cs_v1(vpx_file, f"{CS_ID}-px{H_PX}", cap=None)
    row_of = {int(p): i for i, p in enumerate(plain.idx)}
    Psx = rc.scenario_tensor(vs, cfg_s, MODEL)
    sel_px = [row_of[int(vs.idx[i])] for i in bl.select("B3", K, vs, Psx, seed=r)]
    del Psx
    cross = replace(plain, V=vs.V_full[plain.idx], V_full=vs.V_full, crit=vs.crit,
                    crit_idx=vs.crit_idx, cs_id=f"{CS_ID}-px{H_PX}-cross")
    ach = rc.achievable_gauges(cross)
    ev = RestrictedEval(cross, cfg_e, MODEL, [sel_px, sel_b3_on_v])
    out = {}
    for arm, s in (("selected on V, scored under V^px", sel_b3_on_v),
                   ("selected on V^px, scored under V^px", sel_px)):
        out[arm] = dict(selection=s, n_critical_vpx=int(len(cross.crit_idx)),
                        **{k: v for k, v in ev.evaluate(s, achievable_idx=ach).items()
                           if not k.startswith("per_scenario")})
    return out


def _fmt_row(name, m):
    return (f"{name:<26s}{m['n_devices']:>4d}{m['expected_coverage']:>9.4f}{m['cvar_outage']:>9.3f}"
            f"{m['worst_case_coverage']:>9.3f}{m['service_probability']:>9.3f}{m['n1_achievable']:>9.3f}")


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ms = list(res)
    names = [bl.METHOD_NAMES[m] for m in ms]
    cov = [res[m]["expected_coverage"] for m in ms]
    cvar = [res[m]["cvar_outage"] for m in ms]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].barh(names, cov, color="#4C72B0")
    ax[0].set_xlabel("held-out expected coverage (higher is better)")
    ax[0].set_xlim(0, 1)
    ax[1].barh(names, cvar, color="#C44E52")
    ax[1].set_xlabel("held-out CVaR$_{0.2}$ outage, gauges (lower is better)")
    for a in ax:
        a.invert_yaxis()
        a.grid(axis="x", alpha=0.3)
    ax[1].set_yticklabels([])
    fig.suptitle(f"CS-v3, K = {K}, d = {MIN_DISTANCE:.2f} m, replication r = {R} "
                 "(geometric visibility proxy, not reading accuracy)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--quick", action="store_true", help="S_eval = 200 instead of 1000")
    ap.add_argument("--out", default=os.path.join(HERE, "demo_out"))
    a = ap.parse_args(argv)
    s_eval = 200 if a.quick else 1000
    t0 = time.time()
    print(f"[demo] loading CS-v3 ... ", end="", flush=True)
    scene = load_scene()
    print(f"{scene.n_cand} candidate poses, {len(scene.crit_idx)} critical gauges")
    print(f"[demo] selection tensor (S_sel={S_SEL}, seed {rc.SEL_SEED_BASE + R}) ...", flush=True)
    Ps = selection_tensor(scene)
    print(f"[demo] running nine selectors at K={K} ...", flush=True)
    picks = select(scene, Ps, bl.METHODS)
    print(f"[demo] held-out evaluation (S_eval={s_eval}, seed {rc.EVAL_SEED_BASE + R}) ...", flush=True)
    ev = heldout(scene, {m: s for m, (s, _) in picks.items()}, s_eval)
    print(f"[demo] resolution-aware check (V^px, H={H_PX}) ...", flush=True)
    px = px_check(scene, Ps, picks["B3"][0], s_eval)
    del Ps

    print()
    print(f"Held-out results, CS-v3, K={K}, d={MIN_DISTANCE:.2f} m, r={R}, S_eval={s_eval} "
          f"(geometric visibility proxy)")
    print(f"{'method':<26s}{'dev':>4s}{'E[cov]':>9s}{'CVaR':>9s}{'worst':>9s}{'service':>9s}{'N-1ach':>9s}")
    for m in bl.METHODS:
        print(_fmt_row(f"{m} {bl.METHOD_NAMES[m]}", ev[m]))
    print()
    print(f"ExpectedGreedy under the resolution-aware matrix V^px ({H_PX} px; "
          f"{next(iter(px.values()))['n_critical_vpx']} gauges reachable under V^px)")
    for arm, m in px.items():
        print(f"  {arm:<38s} E[cov] {m['expected_coverage']:.4f}  CVaR {m['cvar_outage']:.3f}")
    print(f"  (for reference, the same V plan under V: E[cov] {ev['B3']['expected_coverage']:.4f})")

    os.makedirs(a.out, exist_ok=True)
    res = {m: {k: v for k, v in ev[m].items() if not k.startswith("per_scenario")} for m in bl.METHODS}
    plot(res, os.path.join(a.out, "demo.png"))
    with open(os.path.join(a.out, "demo_results.json"), "w") as f:
        json.dump(dict(config=dict(cs_id=CS_ID, K=K, min_distance_m=MIN_DISTANCE, r=R, model=MODEL,
                                   S_sel=S_SEL, sel_seed=rc.SEL_SEED_BASE + R, S_eval=s_eval,
                                   eval_seed=rc.EVAL_SEED_BASE + R, vpx_height_px=H_PX,
                                   p_source="visibility_proxy"),
                       heldout=res,
                       selections={m: s for m, (s, _) in picks.items()},
                       selection_runtime_s={m: dt for m, (_, dt) in picks.items()},
                       vpx_expected_greedy=px), f, indent=1, default=float)
    print(f"\n[demo] wrote {os.path.relpath(a.out, HERE)}/demo.png and demo_results.json "
          f"in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
