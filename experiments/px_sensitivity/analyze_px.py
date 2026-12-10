"""Summarise an ORC-P1 run: tables in <out>/tables/px_*.csv/.tex, figure <out>/figures/figG_px_sensitivity.*

    python3 analyze_px.py --run PX01
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import rev_common as rc  # noqa: E402

TAB = os.path.join(str(rc.paths.OUT), "tables")     # <out> = paths.OUT (default <repo>/reproduced)
FIG = os.path.join(str(rc.paths.OUT), "figures")
METHODS = ["B0", "B1", "B3", "B4", "B5", "B5n"]
NAMES = {"B0": "NominalGreedy", "B1": "Cov+Redund", "B3": "ExpCov", "B4": "CVaR-greedy", "B5": "ReliabilityGreedy",
         "B5n": "ReliabilityGreedy-norm"}
ENDPOINTS = [("expected_coverage", True), ("cvar_outage", False)]
BASELINES = ["B1", "B3", "B4"]   # B2 not run here; strongest of the B1-B4 that were run


STATUS = {"CS-v3": "primary", "CS-v1": "secondary", "CS-v2": "SUPERSEDED (D19)"}


def load(runs):
    recs = []
    for run in runs:
        for f in sorted(glob.glob(os.path.join(HERE, "runs", run, "raw", "*", "r*.json"))):
            for x in json.load(open(f)):
                x["run"] = run
                recs.append(x)
    return recs


def get(recs, **kw):
    return [r for r in recs if all(r[k] == v for k, v in kw.items())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, nargs="+")
    a = ap.parse_args()
    R = load(a.run)
    out = dict(run=a.run, status=STATUS, n_records=len(R), reps=sorted({r["r"] for r in R}))
    vpx = json.load(open(os.path.join(str(rc.paths.VPX_DIR), "vpx_summary.json")))
    # ---- table 1: reachable gauges
    reach = []
    for cs, s in vpx["sets"].items():
        for H in (480, 1080):
            h = s[f"H{H}"]
            reach.append(dict(cs_id=cs, status=STATUS.get(cs, ""), H=H, reachable_V=s["reachable_V"], reachable_Vpx=h["reachable_Vpx"],
                              lost=";".join(g.split("MyGauge")[1] for g in h["lost_gauges"]),
                              shortlist_V=s["shortlist_V"], shortlist_Vpx=h["shortlist_Vpx"],
                              frac_visible_pairs_kept=round(h["frac_visible_pairs_kept"], 3),
                              fail_px_only=h["pairs_failing_px_only"], fail_angle_only=h["pairs_failing_angle_only"],
                              fail_both=h["pairs_failing_both"],
                              gauges_1_support_Vpx=sum(v == 1 for k, v in h["supporting_positions_Vpx"].items()),
                              ))
    out["reachable"] = reach
    # ---- table 2: held-out metrics per (cs, H, K, method, arm)
    rows = []
    for cs in sorted({r["cs_id"] for r in R}):
        for H in (480, 1080):
            for K in sorted({r["K"] for r in R}):
                for m in METHODS:
                    for arm in ("sel_on_Vpx", "sel_on_V"):
                        q = get(R, cs_id=cs, H=H, K=K, method=m, arm=arm)
                        if not q:
                            continue
                        row = dict(cs_id=cs, status=STATUS[cs], H=H, K=K, method=m, arm=arm, n_reps=len(q), n_crit_Vpx=q[0]["n_crit_Vpx"])
                        for k in ("nominal_coverage", "expected_coverage", "cvar_outage", "n1_achievable",
                                  "service_probability"):
                            mm, lo, hi = rc.mean_ci([x["heldout_Vpx"][k] for x in q])
                            row[f"Vpx_{k}"] = round(mm, 4); row[f"Vpx_{k}_lo"] = round(lo, 4); row[f"Vpx_{k}_hi"] = round(hi, 4)
                        row["Vpx_gauges_covered_nominal"] = float(np.mean([x["gauges_covered_nominal_Vpx"] for x in q]))
                        row["V_gauges_covered_nominal"] = float(np.mean([x["gauges_covered_nominal_V"] for x in q]))
                        row["pairs_V"] = float(np.mean([x["pairs_V"] for x in q]))
                        row["pairs_Vpx"] = float(np.mean([x["pairs_Vpx"] for x in q]))
                        if arm == "sel_on_V":
                            for k in ("expected_coverage", "cvar_outage", "nominal_coverage"):
                                row[f"V_{k}"] = round(float(np.mean([x["heldout_V"][k] for x in q])), 4)
                            # surviving share of the V critical set covered under V_px
                            row["Vpx_expected_coverage_on_Vcrit"] = round(float(np.mean(
                                [x["heldout_Vpx_on_Vcrit"]["expected_coverage"] for x in q])), 4)
                        rows.append(row)
    out["metrics"] = rows
    # ---- ranking + paired comparisons (arm sel_on_Vpx evaluated under V_px; arm sel_on_V under V as reference)
    cmp_rows = []
    for cs in sorted({r["cs_id"] for r in R}):
        for H in (480, 1080):
            for K in sorted({r["K"] for r in R}):
                rk = {}
                for label, arm, key in (("Vpx", "sel_on_Vpx", "heldout_Vpx"), ("V", "sel_on_V", "heldout_V")):
                    for ep, hib in ENDPOINTS:
                        means = {m: np.mean([x[key][ep] for x in get(R, cs_id=cs, H=H, K=K, method=m, arm=arm)])
                                 for m in METHODS}
                        order = sorted(METHODS, key=lambda m: -means[m] if hib else means[m])
                        rk[(label, ep)] = order
                        strongest = order[[i for i, m in enumerate(order) if m in BASELINES][0]]
                        for prop in ("B5", "B5n"):
                            d = [x[key][ep] - y[key][ep] for x, y in zip(
                                sorted(get(R, cs_id=cs, H=H, K=K, method=prop, arm=arm), key=lambda z: z["r"]),
                                sorted(get(R, cs_id=cs, H=H, K=K, method=strongest, arm=arm), key=lambda z: z["r"]))]
                            mm, lo, hi = rc.mean_ci(d)
                            cmp_rows.append(dict(cs_id=cs, status=STATUS[cs], H=H, K=K, selected_and_scored_on=label, endpoint=ep,
                                                 method=prop, strongest_baseline=strongest, diff=round(mm, 4),
                                                 lo=round(lo, 4), hi=round(hi, 4),
                                                 verdict=rc.classify(d, higher_is_better=hib),
                                                 ranking=">".join(order)))
                # geometric plan vs px-aware plan of the same method, both under V_px (paired)
                for m in METHODS:
                    for ep, hib in ENDPOINTS:
                        d = [x["heldout_Vpx"][ep] - y["heldout_Vpx"][ep] for x, y in zip(
                            sorted(get(R, cs_id=cs, H=H, K=K, method=m, arm="sel_on_Vpx"), key=lambda z: z["r"]),
                            sorted(get(R, cs_id=cs, H=H, K=K, method=m, arm="sel_on_V"), key=lambda z: z["r"]))]
                        mm, lo, hi = rc.mean_ci(d)
                        cmp_rows.append(dict(cs_id=cs, status=STATUS[cs], H=H, K=K, selected_and_scored_on="Vpx_minus_Vplan_under_Vpx",
                                             endpoint=ep, method=m, strongest_baseline="(same method, selected on V)",
                                             diff=round(mm, 4), lo=round(lo, 4), hi=round(hi, 4),
                                             verdict=rc.classify(d, higher_is_better=hib), ranking=""))
    out["comparisons"] = cmp_rows
    os.makedirs(TAB, exist_ok=True)
    for name, rr in (("px_reachable", reach), ("px_heldout_metrics", rows), ("px_comparisons", cmp_rows)):
        with open(os.path.join(TAB, name + ".csv"), "w", newline="") as f:
            keys = list(dict.fromkeys(k for x in rr for k in x))
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rr)
    json.dump(out, open(os.path.join(HERE, "runs", "summary_" + "+".join(a.run) + ".json"), "w"), indent=1, default=float)
    # ---- compact LaTeX table: K=15, CS-v2 (fallback first cs), both H
    lines = [r"% generated by experiments/px_sensitivity/analyze_px.py",
             r"\begin{table}[t]\centering\scriptsize",
             r"\caption{Resolution-aware sensitivity (ORC-P1): held-out expected coverage and CVaR$_{0.2}$ outage "
             r"under $V_{px}$ at $K=15$ (mean over 10 replications). ``on $V_{px}$'': selected on $V_{px}$; ``on $V$'': "
             r"the geometric plan of the same method. Envelope from one bench gauge; sensitivity analysis, not "
             r"readability validation.}\label{tab:px}",
             r"\begin{tabular}{@{}llcccc@{}}\toprule",
             r"Set, $H$ & Method & Cov.\ on $V_{px}$ & Cov.\ on $V$ & CVaR on $V_{px}$ & CVaR on $V$ \\ \midrule"]
    for cs in [c for c in ("CS-v3", "CS-v1") if c in {r["cs_id"] for r in R}]:
        for H in (480, 1080):
            nc = [r for r in rows if r["cs_id"] == cs and r["H"] == H][0]["n_crit_Vpx"]
            for m in METHODS:
                a1 = [r for r in rows if r["cs_id"] == cs and r["H"] == H and r["K"] == 15 and r["method"] == m]
                x = {r["arm"]: r for r in a1}
                lines.append(f"{cs}, {H} ({nc} g.) & {m} & {x['sel_on_Vpx']['Vpx_expected_coverage']:.3f} & "
                             f"{x['sel_on_V']['Vpx_expected_coverage']:.3f} & {x['sel_on_Vpx']['Vpx_cvar_outage']:.2f} & "
                             f"{x['sel_on_V']['Vpx_cvar_outage']:.2f} \\\\")
            lines.append(r"\midrule")
    lines[-1] = r"\bottomrule\end{tabular}\end{table}"
    open(os.path.join(TAB, "px_heldout_K15.tex"), "w").write("\n".join(lines) + "\n")
    make_fig(rows, reach)
    print(json.dumps(reach, indent=1))


def make_fig(rows, reach):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 7, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    css = [c for c in ("CS-v3", "CS-v1") if c in {r["cs_id"] for r in rows}]
    fig, axs = plt.subplots(len(css), 2, figsize=(7.16, 2.1 * len(css)), squeeze=False)
    col = {"B0": "#7f7f7f", "B5n": "#257de0"}
    for i, cs in enumerate(css):
        for j, H in enumerate((480, 1080)):
            ax = axs[i][j]
            for m, mk in (("B0", "s"), ("B5n", "o")):
                for arm, ls, fill in (("sel_on_Vpx", "-", True), ("sel_on_V", "--", False)):
                    q = sorted([r for r in rows if r["cs_id"] == cs and r["H"] == H and r["method"] == m and r["arm"] == arm],
                               key=lambda r: r["K"])
                    K = [r["K"] for r in q]
                    y = [r["Vpx_expected_coverage"] for r in q]
                    lo = [r["Vpx_expected_coverage_lo"] for r in q]; hi = [r["Vpx_expected_coverage_hi"] for r in q]
                    ax.plot(K, y, ls=ls, marker=mk, ms=3.5, color=col[m], mfc=col[m] if fill else "white", lw=1,
                            label=f"{m}, selected on {'V_px' if arm == 'sel_on_Vpx' else 'V'}")
                    ax.fill_between(K, lo, hi, color=col[m], alpha=0.12 if fill else 0.06, lw=0)
            nc = [r for r in rows if r["cs_id"] == cs and r["H"] == H][0]["n_crit_Vpx"]
            nv = [x for x in reach if x["cs_id"] == cs and x["H"] == H][0]["reachable_V"]
            ax.set_title(f"{cs}, {H}-px sensor: {nc}/{nv} gauges reachable under V_px", fontsize=7)
            ax.set_ylim(0, 1); ax.set_xticks([10, 15, 20, 30]); ax.set_xlabel("budget K"); ax.grid(color="#e0e0e0", lw=0.4)
            if j == 0:
                ax.set_ylabel("held-out expected coverage\nunder V_px")
            if i == 0 and j == 1:
                ax.legend(frameon=False, fontsize=5.8, loc="lower right")
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"figG_px_sensitivity.{ext}"), dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
