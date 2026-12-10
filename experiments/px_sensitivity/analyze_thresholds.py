"""ORC-D14: summarize the envelope-threshold sensitivity run (run_px_thresholds.py).

Per variant: mean and 95% t-interval (df = n-1, rev_common convention t = 2.262 for n = 10) of expected screened
coverage (all 28 V-reachable gauges) for K15 on V, K15 on V_px, K10 on V_px and K30 on V, and the paired differences
  (a) K15(V_px) - K15(V)     (b) K10(V_px) - K30(V)
with the ORC-D14 decision rule (robust at 480 px if both intervals exclude 0 in the positive direction).
Also checks that the (17.47 px, 35 deg) variant reproduces PX02-CSv3.

    python3 analyze_thresholds.py --run-id PX03-thr
reads experiments/px_sensitivity/runs/<id>/ if present, else the shipped results/px_sensitivity/<id>/ (same for the
PX02-CSv3 check); writes thresholds_summary.json (next to a local run, else to <out>/px_sensitivity/<id>/) and <out>/tables/table_px_thresholds.tex (<out> = paths.OUT).
The shipped table is results/tables/table_px_thresholds.tex (Table S5).
"""
import argparse
import glob
import json
import os

import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
import paths  # noqa: E402

T = {10: 2.262}
OUT_TEX = os.path.join(str(paths.OUT), "tables", "table_px_thresholds.tex")


def run_dir(run_id):
    local = os.path.join(HERE, "runs", run_id)
    return local if os.path.isdir(local) else os.path.join(str(paths.RESULTS), "px_sensitivity", run_id)


PX02 = os.path.join(run_dir("PX02-CSv3"), "raw", "CS-v3")


def ci(x):
    x = np.asarray(x, float)
    h = T[len(x)] * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def check_px02(recs):
    """(17.47, 35) must equal the PX02-CSv3 ExpectedGreedy values used by make_numbers.px_ci."""
    worst = 0.0
    for f in sorted(glob.glob(os.path.join(PX02, "r*.json"))):
        for x in json.load(open(f)):
            if x["method"] != "B3" or x["K"] not in (10, 15, 30):
                continue
            H = x["H"]
            name = f"H{H}_d17.47_a35"
            if x["arm"] == "sel_on_V":
                ref = x["heldout_Vpx_on_Vcrit"]["expected_coverage"]
            else:
                ref = x["heldout_Vpx"]["expected_coverage"] * x["n_crit_Vpx"] / x["n_crit_V"]
            mine = [y["expected_coverage"] for y in recs
                    if y["variant"] == name and y["r"] == x["r"] and y["K"] == x["K"] and y["arm"] == x["arm"]]
            if mine:
                worst = max(worst, abs(mine[0] - ref))
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args()
    run = run_dir(a.run_id)
    recs = [y for f in sorted(glob.glob(os.path.join(run, "raw", "r*.json"))) for y in json.load(open(f))]
    stamp = json.load(open(os.path.join(run, "run_stamp.json")))
    reps = sorted({y["r"] for y in recs})
    get = lambda v, K, arm: np.array([next(y["expected_coverage"] for y in recs  # noqa: E731
                                           if y["variant"] == v and y["r"] == r and y["K"] == K and y["arm"] == arm)
                                      for r in reps])
    rows = []
    for v, info in stamp["variants"].items():
        k15v, k15p, k10p, k30v = get(v, 15, "sel_on_V"), get(v, 15, "sel_on_Vpx"), get(v, 10, "sel_on_Vpx"), get(v, 30, "sel_on_V")
        da, db = ci(k15p - k15v), ci(k10p - k30v)
        rows.append(dict(variant=v, H=info["H"], d0=info["d0"], theta0=info["theta0"],
                         frac_pairs_kept=info["frac_pairs_kept"], reachable_Vpx=info["reachable_Vpx"],
                         reachable_V=info["reachable_V"], K15_V=ci(k15v), K15_Vpx=ci(k15p), K10_Vpx=ci(k10p),
                         K30_V=ci(k30v), diff_a=da, diff_b=db, a_pos=da[1] > 0, b_pos=db[1] > 0,
                         b_neg=db[2] < 0))
    low = [r for r in rows if r["H"] == 480]
    summ = dict(run_id=a.run_id, n_reps=len(reps), t=T[len(reps)], px02_max_abs_diff=check_px02(recs),
                n_low=len(low), n_low_a=sum(r["a_pos"] for r in low), n_low_b=sum(r["b_pos"] for r in low),
                n_low_both=sum(r["a_pos"] and r["b_pos"] for r in low),
                failures_low=[r["variant"] for r in low if not (r["a_pos"] and r["b_pos"])], rows=rows)
    sdir = run if run.startswith(os.path.join(HERE, "runs")) else os.path.join(str(paths.OUT), "px_sensitivity", a.run_id)
    os.makedirs(sdir, exist_ok=True)
    json.dump(summ, open(os.path.join(sdir, "thresholds_summary.json"), "w"), indent=1)

    f3 = lambda c: "%.3f" % c[0]  # noqa: E731
    fd = lambda c: "%+.3f [%+.3f, %+.3f]" % c  # noqa: E731
    L = [r"\begin{tabular}{@{}rrrrcccc@{}}", r"\toprule",
         r"$H$ & $d_0$ & $\theta_0$ & Reach. & 15 on $V$ & 15 on $V^{\mathrm{px}}$ & 30 on $V$ & 10 on $V^{\mathrm{px}}$ \\",
         r"\midrule"]
    for r in rows:
        mark = lambda ok: "" if ok else r"$^{\dagger}$"  # noqa: E731
        L.append(r"%d & %.1f & %.0f & %d & %s & %s%s & %s & %s%s \\" % (
            r["H"], r["d0"], r["theta0"], r["reachable_Vpx"], f3(r["K15_V"]), f3(r["K15_Vpx"]),
            mark(r["a_pos"]), f3(r["K30_V"]), f3(r["K10_Vpx"]), mark(r["b_pos"])))
    L += [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(os.path.dirname(OUT_TEX), exist_ok=True)
    open(OUT_TEX, "w").write("\n".join(L) + "\n")
    print(json.dumps({k: v for k, v in summ.items() if k != "rows"}, indent=1))
    for r in rows:
        print(r["variant"], r["reachable_Vpx"], "a", fd(r["diff_a"]), "b", fd(r["diff_b"]))


if __name__ == "__main__":
    main()
