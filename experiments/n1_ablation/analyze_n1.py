"""Process a WP3 N-1 ablation run: summaries, paired differences, G3, oracle
gaps, scaling, Figure C and the n1_* tables.

  python3 analyze_n1.py --run-dir runs/N1-01-CSv1

Geometric visibility proxy throughout; no surrogate optimizer is called exact.
"""
import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "common")))
import rev_common as rc  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "src")))
import paths  # noqa: E402
REV = str(paths.OUT)   # tables/ and figures/ of a re-run are written here (default <repo>/reproduced)
HIGHER = {"expected_coverage": True, "cvar_outage": False, "n1_achievable": True,
          "worst_case_coverage": True, "service_probability": True, "nominal_coverage": True,
          "expected_outage": False, "n1_resilience": True}
METRICS = list(HIGHER)
VARIANTS = ["A", "B", "C", "D", "B5n", "LS", "LSn"]
LABEL = {"A": "A: B5 (no N-1)", "B": "B: B5+N1", "C": "C: B5+N1lazy(M=50)",
         "D": "D: B5n+N1", "B5n": "B5n (no N-1)", "LS": "LS: swap search on B obj. from B5",
         "LSn": "LSn: swap search on D obj. from B5n"}
PAIRS = [("B", "A"), ("C", "A"), ("LS", "A"), ("D", "B5n"), ("LSn", "B5n"), ("D", "A")]
G3_PAIRS = [("B", "A"), ("C", "A"), ("D", "B5n")]


def write_csv(path, rows):
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--no-publish", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for published tables/figure, e.g. CSv2")
    ap.add_argument("--provisional", action="store_true")
    a = ap.parse_args()
    T = defaultdict(dict)
    for f in glob.glob(os.path.join(a.run_dir, "raw", "*", "r*", "K*_*.json")):
        # only replications that completed (per_scenario.npz is written last)
        if not os.path.exists(os.path.join(os.path.dirname(f), "per_scenario.npz")):
            continue
        d = json.load(open(f))
        T[(d["K"], d["variant"])][d["r"]] = d
    Ks = sorted({k for k, _ in T})
    have = lambda K, var: (K, var) in T and len(T[(K, var)]) > 0
    reps = sorted(T[(Ks[0], "A")])
    out = os.path.join(a.run_dir, "processed")
    os.makedirs(out, exist_ok=True)

    def v(K, var, key):
        rows = [T[(K, var)][r] for r in reps]
        if key in HIGHER:
            return np.array([x["heldout"][key] for x in rows], float)
        if key.startswith("J_"):
            return np.array([x["J_sel"][key[2:]] for x in rows], float)
        if key == "n1_ach_sel":
            return np.array([x["terms_sel"]["n1_ach"] for x in rows], float)
        return np.array([x[key] for x in rows], float)

    summ = []
    for K in Ks:
        for var in VARIANTS:
            if not have(K, var):
                continue
            row = dict(K=K, variant=var, label=LABEL[var], n_reps=len(reps))
            for key in METRICS + ["jaccard_vs_B5", "runtime_s", "peak_mem_bytes", "J_B", "J_D",
                                  "n1_ach_sel"]:
                m, lo, hi = rc.mean_ci(v(K, var, key))
                row[key] = m; row[key + "_lo"] = lo; row[key + "_hi"] = hi
            if var in ("LS", "LSn"):
                row["ls_passes_mean"] = float(np.mean(v(K, var, "ls_passes")))
                row["ls_all_converged"] = bool(all(T[(K, var)][r]["ls_converged"] for r in reps))
            summ.append(row)
    write_csv(os.path.join(out, "n1_summary.csv"), summ)
    if "heldout_cs1crit" in T[(Ks[0], "A")][reps[0]]:
        cont = []
        for K in Ks:
            for var in VARIANTS:
                if not have(K, var):
                    continue
                row = dict(K=K, variant=var, gauge_set="CS-v1 24 critical (secondary continuity)")
                for met in METRICS:
                    x = np.array([T[(K, var)][r]["heldout_cs1crit"][met] for r in reps])
                    m, lo, hi = rc.mean_ci(x)
                    row[met] = m; row[met + "_lo"] = lo; row[met + "_hi"] = hi
                cont.append(row)
        write_csv(os.path.join(out, "n1_summary_cs1crit.csv"), cont)

    pdiff = []
    for K in Ks:
        for x, y in PAIRS:
            if not (have(K, x) and have(K, y)):
                continue
            for met in METRICS:
                d = v(K, x, met) - v(K, y, met)
                m, lo, hi = rc.mean_ci(d)
                ident = bool(np.allclose(d, 0))
                cls = "inconclusive" if ident else rc.classify(d, HIGHER[met])
                same_sets = all(sorted(T[(K, x)][r]["selected_candidate_indices"]) ==
                                sorted(T[(K, y)][r]["selected_candidate_indices"]) for r in reps)
                pdiff.append(dict(K=K, variant=x, reference=y, metric=met, mean_diff=m, ci_lo=lo,
                                  ci_hi=hi, classification=cls, arms_identical=ident,
                                  identical_selections_all_reps=same_sets,
                                  n_reps_selection_differs=int(sum(
                                      sorted(T[(K, x)][r]["selected_candidate_indices"]) !=
                                      sorted(T[(K, y)][r]["selected_candidate_indices"]) for r in reps))))
    write_csv(os.path.join(out, "n1_paired.csv"), pdiff)

    # G3
    g3 = {}
    for K in Ks:
        for x, y in G3_PAIRS:
            rows = [p for p in pdiff if p["K"] == K and p["variant"] == x and p["reference"] == y
                    and p["metric"] in ("expected_coverage", "cvar_outage", "n1_achievable")]
            changed = [p["metric"] for p in rows if p["ci_lo"] > 0 or p["ci_hi"] < 0]
            g3[f"K{K}:{x}_vs_{y}"] = dict(
                materially_changes=bool(changed), metrics_ci_excludes_0=changed,
                n_reps_selection_differs=rows[0]["n_reps_selection_differs"],
                diffs={p["metric"]: [p["mean_diff"], p["ci_lo"], p["ci_hi"], p["classification"]]
                       for p in rows})

    # local-search improvement on the B objective (selection scenarios)
    ls_rows = []
    for K in Ks:
        if not have(K, "LS"):
            continue
        for var in ("A", "B", "C"):
            d = v(K, "LS", "J_B") - v(K, var, "J_B")
            m, lo, hi = rc.mean_ci(d)
            ls_rows.append(dict(K=K, variant=var, objective="B (w_risk=0.25, w_n1=1, achievable)",
                                ls_improvement_mean=m, lo=lo, hi=hi, max=float(d.max()),
                                n_reps_ls_improves=int((d > 1e-9).sum()),
                                note=("A does not optimize objective B; shown for reference"
                                      if var == "A" else "same objective")))
        if not have(K, "LSn"):
            continue
        d = v(K, "LSn", "J_D") - v(K, "D", "J_D")
        m, lo, hi = rc.mean_ci(d)
        ls_rows.append(dict(K=K, variant="D", objective="D (w_risk=1/24, w_n1=1)",
                            ls_improvement_mean=m, lo=lo, hi=hi, max=float(d.max()),
                            n_reps_ls_improves=int((d > 1e-9).sum()),
                            note="LSn starts from B5n, not from D"))
    write_csv(os.path.join(out, "n1_localsearch_improvement.csv"), ls_rows)

    # oracle
    orc = []
    for f in sorted(glob.glob(os.path.join(a.run_dir, "oracle", "oracle_r*.json"))):
        orc += json.load(open(f))
    oagg = []
    if orc:
        keys = sorted({(r["n"], r["k"], r["variant"], r["objective"]) for r in orc})
        for n, k, var, obj in keys:
            rs = [r for r in orc if (r["n"], r["k"], r["variant"], r["objective"]) == (n, k, var, obj)]
            g = np.array([r["gap"] for r in rs]); rg = np.array([r["rel_gap"] for r in rs])
            oagg.append(dict(n=n, k=k, variant=var, objective=obj, n_reps=len(rs),
                             frac_optimal=float(np.mean([r["optimal"] for r in rs])),
                             gap_mean=float(g.mean()), gap_max=float(g.max()),
                             rel_gap_mean=float(rg.mean()), rel_gap_max=float(rg.max()),
                             oracle_sets=int(rs[0]["oracle_n_sets"]),
                             oracle_runtime_s_mean=float(np.mean([r["oracle_runtime_s"] for r in rs])),
                             oracle_n1_ach_max=float(max(r["oracle_n1_ach"] for r in rs)),
                             oracle_B_equals_oracle_A_all=bool(all(r["oracle_B_equals_oracle_A"] for r in rs))))
        write_csv(os.path.join(out, "n1_oracle_gaps.csv"), oagg)

    scal = []
    for f in glob.glob(os.path.join(a.run_dir, "scaling", "*.json")):
        scal += json.load(open(f))
    if scal:
        write_csv(os.path.join(out, "n1_scaling.csv"), scal)

    with open(os.path.join(out, "g3_verdict.json"), "w") as f:
        json.dump(dict(rule="G3: including N-1 materially changes the solution if the paired CI of "
                            "expected coverage, CVaR outage or N-1_achievable excludes 0",
                       primary_K=15, verdicts=g3), f, indent=1)

    if a.no_publish:
        return
    tables = os.path.join(REV, "tables")
    os.makedirs(tables, exist_ok=True)
    os.makedirs(os.path.join(REV, "figures"), exist_ok=True)
    tag = f"_{a.tag}" if a.tag else ""
    for name in ("n1_summary.csv", "n1_paired.csv", "n1_oracle_gaps.csv", "n1_scaling.csv",
                 "n1_localsearch_improvement.csv", "n1_summary_cs1crit.csv"):
        src = os.path.join(out, name)
        if os.path.exists(src):
            with open(src) as fi, open(os.path.join(tables, name.replace(".csv", tag + ".csv")), "w") as fo:
                fo.write(fi.read())
    stamp = json.load(open(os.path.join(a.run_dir, "run_stamp.json")))
    cs_id = stamp.get("cs_id", "CS-v1") + (" PROVISIONAL" if a.provisional else "")
    # LaTeX summary at K = 15 and 30
    L = [r"% Generated by experiments/n1_ablation/analyze_n1.py -- do not edit",
         r"\begin{table}[t]", r"\centering\scriptsize",
         r"\caption{N-1 ablation (" + cs_id + r", corrected model, held-out, 10 replications, mean "
         r"[95\% t-CI]). N-1$_{ach}$ excludes the single-support gauge. Geometric visibility "
         r"proxy. LS is a local search, not an exact optimum.}",
         r"\label{tab:n1_ablation" + tag.replace("_", "") + "}", r"\setlength{\tabcolsep}{2pt}",
         r"\begin{tabular}{llcccc}", r"\hline",
         r"K & Variant & E[cov] & CVaR$_{0.2}$ & N-1$_{ach}$ & Jacc. vs B5 \\", r"\hline"]
    for K in [k for k in (15, 30) if k in Ks]:
        for row in [s for s in summ if s["K"] == K]:
            L.append(f"{K} & {row['variant']} & {row['expected_coverage']:.3f} "
                     f"[{row['expected_coverage_lo']:.3f},{row['expected_coverage_hi']:.3f}] & "
                     f"{row['cvar_outage']:.2f} [{row['cvar_outage_lo']:.2f},{row['cvar_outage_hi']:.2f}] & "
                     f"{row['n1_achievable']:.3f} [{row['n1_achievable_lo']:.3f},{row['n1_achievable_hi']:.3f}] & "
                     f"{row['jaccard_vs_B5']:.2f} \\\\")
        L.append(r"\hline")
    L += [r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(tables, f"n1_ablation_table{tag}.tex"), "w") as f:
        f.write("\n".join(L) + "\n")
    figure(summ, scal, Ks, os.path.join(REV, "figures", f"figC_n1_ablation{tag}"), cs_id)
    print(json.dumps({k: (v["materially_changes"], v["metrics_ci_excludes_0"], v["n_reps_selection_differs"])
                      for k, v in g3.items()}, indent=1))


def figure(summ, scal, Ks, base, cs_id="CS-v1"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6,
                         "legend.fontsize": 6, "pdf.fonttype": 42})
    st = {"A": ("#d62728", "v", "-"), "B": ("#1f77b4", "o", "--"), "C": ("#17becf", "s", ":"),
          "D": ("#9467bd", "P", "--"), "B5n": ("#8c564b", "D", "-"), "LS": ("#2ca02c", "^", "-.")}
    fig, axes = plt.subplots(3, 1, figsize=(3.45, 5.6))
    for ax, met, lab in ((axes[0], "n1_achievable", "N-1 achievable (held-out)"),
                         (axes[1], "cvar_outage", r"CVaR$_{0.2}$ outage (gauges)")):
        for var, (c, mk, ls) in st.items():
            rows = [s for s in summ if s["variant"] == var]
            x = [r["K"] for r in rows]
            ax.fill_between(x, [r[met + "_lo"] for r in rows], [r[met + "_hi"] for r in rows],
                            color=c, alpha=0.15, lw=0)
            ax.plot(x, [r[met] for r in rows], color=c, marker=mk, ls=ls, lw=0.9, ms=3,
                    label=LABEL[var])
        ax.set_xticks(Ks); ax.set_xlabel("Camera budget K"); ax.set_ylabel(lab)
        ax.grid(alpha=0.3, lw=0.4)
    axes[0].legend(loc="upper left", frameon=False, fontsize=5.5)
    axes[0].set_title(f"{cs_id}, corrected model: mean, 95% t-CI (10 reps)", fontsize=6.5)
    ax = axes[2]
    if scal:
        for var, (c, mk, ls) in list(st.items()) + [("LS(only)", ("#2ca02c", "^", "-."))]:
            rows = sorted([s for s in scal if s["variant"] == var], key=lambda s: s["n_cand"])
            if not rows:
                continue
            ax.plot([r["n_cand"] for r in rows], [r["runtime_s"] for r in rows], color=c, marker=mk,
                    ls=ls, lw=0.9, ms=3, label=var)
        ax.set_xscale("log"); ax.set_yscale("log")
        cnts = sorted({r["n_cand"] for r in scal})
        ax.set_xticks(cnts); ax.set_xticklabels([str(c) for c in cnts]); ax.minorticks_off()
        ax.set_xlabel(f"Candidate count (K = 15, r = 0, {cs_id.split()[0]})"); ax.set_ylabel("Selection runtime (s)")
        ax.legend(ncol=3, frameon=False, fontsize=5.5); ax.grid(alpha=0.3, lw=0.4, which="both")
    fig.tight_layout(pad=0.3, h_pad=0.5)
    fig.savefig(base + ".pdf"); fig.savefig(base + ".png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
