"""Process a WP1 equal-budget run: CIs, paired differences, G1, Figure A, Table B.

  python3 analyze_equal_budget.py --run-dir runs/EB01-CSv1 [--tag CSv1]

Writes <run-dir>/processed/{independent_eval,method_summary,paired_differences,
decomposition}.csv and g1_verdict.json, and (for the primary model) the
figure <out>/figures/figA_equal_budget*.pdf/.png and the table
<out>/tables/tableB_equal_budget*.csv/.tex (<out> = paths.OUT, default <repo>/reproduced).

Every number is geometric visibility under the uncertainty model
(p_source = visibility_proxy); none is a gauge-reading accuracy.
"""
from __future__ import annotations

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
METRICS = ["nominal_coverage", "expected_coverage", "worst_case_coverage", "cvar_outage",
           "expected_outage", "service_probability", "service_achievable",
           "n1_resilience", "n1_achievable", "n_devices", "n_distinct_positions",
           "runtime_s"]
HIGHER = {"nominal_coverage": True, "expected_coverage": True, "worst_case_coverage": True,
          "cvar_outage": False, "expected_outage": False, "service_probability": True,
          "service_achievable": True, "n1_resilience": True, "n1_achievable": True,
          "runtime_s": False}
DIFF_METRICS = [m for m in METRICS if m in HIGHER]
PROPOSED = ["B5", "B5n"]
COMPARATORS = ["B1", "B2", "B3", "B4", "B6"]
G1_BASE = ["B1", "B2", "B3", "B4"]
PRIMARY = ["expected_coverage", "cvar_outage"]
NAMES = {"B0": "NominalGreedy", "B1": "CoverageRedundancy", "B2": "GreedyComposite",
         "B3": "ExpectedGreedy", "B4": "RiskAwareGreedy", "B5": "ReliabilityGreedy",
         "B5n": "ReliabilityGreedyNorm", "B6": "RobustMaxMin", "RND": "RandomFeasible"}


def load(run_dir):
    rows = []
    for f in glob.glob(os.path.join(run_dir, "raw", "*", "r*", "K*_*.json")):
        d = json.load(open(f))
        rec = dict(model=d["model"], cs_id=d["cs_id"], r=d["r"], K=d["K"], method=d["method"])
        for split in ("heldout", "insample"):
            for k, v in d[split].items():
                rec[f"{split}:{k}"] = v
        rec["heldout:runtime_s"] = d["runtime_s"]
        for k, v in d.get("heldout_cs1crit", {}).items():
            rec[f"cs1crit:{k}"] = v
        rec["sel"] = tuple(d["selected_candidate_indices"])
        rows.append(rec)
    return rows


def index(rows):
    T = defaultdict(dict)            # (model, K, method) -> {r: rec}
    for x in rows:
        T[(x["model"], x["K"], x["method"])][x["r"]] = x
    return T


def vec(T, model, K, method, metric, reps):
    d = T[(model, K, method)]
    return np.array([d[r][f"heldout:{metric}"] for r in reps], dtype=np.float64)


def fmt_ci(m, lo, hi, nd=3):
    return f"{m:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def paired(T, model, K, m, comp, compK, metric, reps):
    a = vec(T, model, K, m, metric, reps)
    b = vec(T, model, compK, comp, metric, reps)
    d = a - b
    mean, lo, hi = rc.mean_ci(d)
    cls = rc.classify(d, HIGHER[metric])
    if np.allclose(d, 0):
        cls = "inconclusive"      # identical arms; mean_ci gives a zero-width CI
    return dict(model=model, K=K, method=m, comparator=comp, comparator_K=compK,
                metric=metric, higher_is_better=HIGHER[metric], mean_diff=mean,
                ci_lo=lo, ci_hi=hi, classification=cls,
                arms_identical=bool(np.allclose(d, 0)), n_reps=len(d),
                per_rep=" ".join(f"{v:.5g}" for v in d))


def g1(T, model, reps, K=15):
    """Decision rule G1 (PREREGISTRATION §8) at K = 15."""
    out = {}
    # strongest baseline per endpoint = best mean among B1-B4
    strongest = {}
    for ep in PRIMARY:
        means = {b: vec(T, model, K, b, ep, reps).mean() for b in G1_BASE}
        strongest[ep] = (max if HIGHER[ep] else min)(means, key=means.get)
    for m in PROPOSED:
        cls = {(b, ep): paired(T, model, K, m, b, K, ep, reps)["classification"]
               for b in G1_BASE for ep in PRIMARY}
        vals = list(cls.values())
        all_better = all(v == "better" for v in vals)
        some_better = any(v == "better" for v in vals)
        any_worse = any(v == "worse" for v in vals)
        vs_strong = {ep: cls[(strongest[ep], ep)] for ep in PRIMARY}
        unsupported = all(v in ("worse", "inconclusive") for v in vs_strong.values())
        qualified = some_better and not any_worse and not all_better
        if all_better:
            verdict = "SURVIVES"
        elif unsupported:
            verdict = "UNSUPPORTED"
        elif qualified:
            verdict = "QUALIFIED"
        else:
            verdict = "NOT COVERED (mixed)"
        out[m] = dict(verdict=verdict, classifications={f"{b}|{ep}": v for (b, ep), v in cls.items()},
                      strongest_baseline=strongest, vs_strongest=vs_strong,
                      literal_flags=dict(all_better=all_better, qualified_clause=qualified,
                                         unsupported_clause=unsupported))
    order = ["SURVIVES", "QUALIFIED", "NOT COVERED (mixed)", "UNSUPPORTED"]
    best = min((out[m]["verdict"] for m in PROPOSED), key=order.index)
    return dict(K=K, model=model, per_method=out, overall=best,
                rule="SURVIVES: B5 or B5n better than every B1-B4 on both primary endpoints; "
                     "QUALIFIED: better than some, inconclusive (never worse) vs the rest; "
                     "UNSUPPORTED: worse or inconclusive vs the strongest of B1-B4 on both "
                     "endpoints (strongest = best mean per endpoint). UNSUPPORTED is checked "
                     "before QUALIFIED because the two clauses can overlap (see §9 deviation log).")


def write_csv(path, rows, fields=None):
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def figure(T, model, reps, Ks, path_base, title_note=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6,
                         "legend.fontsize": 6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6, "pdf.fonttype": 42})
    style = {"B1": ("#7f7f7f", "s", "--"), "B2": ("#bcbd22", "D", "--"),
             "B3": ("#1f77b4", "o", "-"), "B4": ("#2ca02c", "^", "-"),
             "B5": ("#d62728", "v", "-"), "B5n": ("#9467bd", "P", "-")}
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 4.3), sharex=True)
    for ax, metric, lab in ((axes[0], "expected_coverage", "Expected coverage (held-out)"),
                            (axes[1], "cvar_outage", r"CVaR$_{0.2}$ outage (gauges)")):
        for m, (c, mk, ls) in style.items():
            st = [rc.mean_ci(vec(T, model, K, m, metric, reps)) for K in Ks]
            mu = np.array([s[0] for s in st]); lo = np.array([s[1] for s in st])
            hi = np.array([s[2] for s in st])
            ax.fill_between(Ks, lo, hi, color=c, alpha=0.18, lw=0)
            ax.plot(Ks, mu, color=c, marker=mk, ls=ls, lw=0.9, ms=3,
                    label=f"{m} {NAMES[m]}")
        b0 = rc.mean_ci(vec(T, model, 9, "B0", metric, reps))
        ax.errorbar([9], [b0[0]], yerr=[[b0[0] - b0[1]], [b0[2] - b0[0]]], color="k",
                    marker="*", ms=6, ls="none", capsize=2, lw=0.8, label="B0 NominalGreedy (9 cams)")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3, lw=0.4)
    axes[1].set_xlabel("Camera budget K (distinct positions)")
    axes[1].set_xticks(Ks)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=2, loc="lower center", frameon=False, handlelength=1.8,
               bbox_to_anchor=(0.5, 0.0))
    axes[0].set_title(f"{model} model, {title_note.strip(', ')}: mean, 95% t-CI (10 reps)",
                      fontsize=6.5)
    fig.tight_layout(pad=0.3, h_pad=0.4, rect=(0, 0.13, 1, 1))
    fig.savefig(path_base + ".pdf")
    fig.savefig(path_base + ".png", dpi=300)
    plt.close(fig)


def table_b(T, model, reps, path_base, cs_id, Ks=(15, 10, 20)):
    methods = ["B0", "B1", "B2", "B3", "B4", "B5", "B5n", "B6", "RND"]
    cols = [("expected_coverage", "E[cov]", 3), ("cvar_outage", "CVaR$_{0.2}$", 2),
            ("worst_case_coverage", "Worst", 3), ("service_probability", "Service", 3),
            ("n1_achievable", "N-1$_{ach}$", 3)]
    rows = []
    for K in Ks:
        for m in methods:
            kk = 9 if m == "B0" else K
            row = dict(model=model, cs_id=cs_id, K=K, method=m, method_name=NAMES[m],
                       devices=int(vec(T, model, kk, m, "n_devices", reps).mean()))
            for met, _, nd in cols:
                mu, lo, hi = rc.mean_ci(vec(T, model, kk, m, met, reps))
                row[met] = round(mu, 4); row[met + "_lo"] = round(lo, 4); row[met + "_hi"] = round(hi, 4)
            for met in PRIMARY:
                if m in PROPOSED or m == "RND":
                    row[f"vs_B5_{met}"] = ""
                else:
                    row[f"vs_B5_{met}"] = paired(T, model, K, "B5", m, kk, met, reps)["classification"]
            rows.append(row)
    write_csv(path_base + ".csv", rows)
    L = [r"% Generated by experiments/equal_budget/analyze_equal_budget.py -- do not edit",
         r"\begin{table*}[t]", r"\centering\scriptsize",
         r"\caption{Equal-budget comparison (%s, %s model; held-out, 10 replications, mean "
         r"[95\%% t-CI]). Geometric visibility proxy, not reading accuracy. B0 stops at nominal "
         r"saturation (%d cameras) at every budget.}" % (cs_id, model.replace("_", r"\_"),
                                                         rows[0]["devices"]),
         r"\label{tab:equal_budget_%s}" % model.replace("_", ""),
         r"\setlength{\tabcolsep}{2pt}",
         r"\begin{tabular}{llccccc}", r"\hline",
         "K & Method & " + " & ".join(c[1] for c in cols) + r" \\", r"\hline"]
    for K in Ks:
        for r in [x for x in rows if x["K"] == K]:
            cells = []
            for met, _, nd in cols:
                cells.append(f"{r[met]:.{nd}f} [{r[met+'_lo']:.{nd}f},{r[met+'_hi']:.{nd}f}]")
            L.append(f"{K if r['method']!='B0' else '9$^\\dagger$'} & {r['method']} & " + " & ".join(cells) + r" \\")
        L.append(r"\hline")
    L += [r"\end{tabular}", r"\\[2pt]$^\dagger$B0 is evaluated at its own device count.",
          r"\end{table*}"]
    with open(path_base + ".tex", "w") as f:
        f.write("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--primary-model", default="corrected")
    ap.add_argument("--provisional", action="store_true")
    ap.add_argument("--no-publish", action="store_true",
                    help="do not write <out>/figures and <out>/tables")
    a = ap.parse_args(argv)
    rows = load(a.run_dir)
    T = index(rows)
    models = sorted({x["model"] for x in rows})
    cs_id = rows[0]["cs_id"] + (" PROVISIONAL" if a.provisional else "")
    Ks = sorted({x["K"] for x in rows})
    methods = sorted({x["method"] for x in rows})
    out = os.path.join(a.run_dir, "processed")
    os.makedirs(out, exist_ok=True)

    long = []
    for x in sorted(rows, key=lambda x: (x["model"], x["K"], x["method"], x["r"])):
        for split in ("heldout", "insample"):
            for met in METRICS:
                key = f"{split}:{met}"
                if key in x:
                    long.append(dict(model=x["model"], cs_id=x["cs_id"], r=x["r"], K=x["K"],
                                     method=x["method"], split=split, metric=met, value=x[key]))
    write_csv(os.path.join(out, "independent_eval.csv"), long)

    summ = []
    for model in models:
        reps = sorted(T[(model, Ks[0], methods[0])])
        for K in Ks:
            for m in methods:
                jac = []
                for met in METRICS:
                    mu, lo, hi = rc.mean_ci(vec(T, model, K, m, met, reps))
                    summ.append(dict(model=model, cs_id=cs_id, K=K, method=m,
                                     method_name=NAMES[m], metric=met, mean=mu, ci_lo=lo,
                                     ci_hi=hi, n_reps=len(reps)))
    write_csv(os.path.join(out, "method_summary.csv"), summ)

    pdiff, decomp, verdicts = [], [], {}
    for model in models:
        reps = sorted(T[(model, Ks[0], methods[0])])
        for K in Ks:
            for m in PROPOSED:
                for c in COMPARATORS:
                    for met in DIFF_METRICS:
                        pdiff.append(paired(T, model, K, m, c, K, met, reps))
                for met in DIFF_METRICS:
                    pdiff.append(paired(T, model, K, m, "B0", 9, met, reps))
            for m in [x for x in methods if x != "B0"]:
                for met in PRIMARY + ["worst_case_coverage", "service_probability", "n1_achievable"]:
                    d = paired(T, model, K, m, "B0", 9, met, reps)
                    d["effect"] = "a_budget(method@K - B0@own count)"
                    decomp.append(d)
            for m in [x for x in methods if x not in ("B0", "B1")]:
                for met in PRIMARY:
                    d = paired(T, model, K, m, "B1", K, met, reps)
                    d["effect"] = "b_selection_method(method - B1 at fixed K)"
                    decomp.append(d)
            for m in ("B4", "B5", "B5n"):
                for met in PRIMARY + ["worst_case_coverage", "service_probability", "n1_achievable"]:
                    d = paired(T, model, K, m, "B3", K, met, reps)
                    d["effect"] = "c_reliability_objective(method - B3 expected-only)"
                    decomp.append(d)
        if 15 in Ks:
            verdicts[model] = g1(T, model, reps, 15)
            # The submitted 9-vs-15 comparison under the new protocol.
            ex = {}
            for met in PRIMARY + ["worst_case_coverage", "service_probability", "n1_achievable"]:
                tot = paired(T, model, 15, "B5", "B0", 9, met, reps)
                bud = paired(T, model, 15, "B1", "B0", 9, met, reps)
                sel = paired(T, model, 15, "B5", "B1", 15, met, reps)
                ex[met] = {k: dict(mean=v["mean_diff"], ci=[v["ci_lo"], v["ci_hi"]],
                                   cls=v["classification"])
                           for k, v in (("B5@15 - B0@9 (total, as submitted)", tot),
                                        ("B1@15 - B0@9 (budget via redundancy fill)", bud),
                                        ("B5@15 - B1@15 (method at equal budget)", sel))}
            verdicts[model]["budget_effect_example_9_vs_15"] = ex
    write_csv(os.path.join(out, "paired_differences.csv"), pdiff)
    fields = ["effect"] + [k for k in decomp[0] if k != "effect"]
    write_csv(os.path.join(out, "decomposition.csv"), decomp, fields)

    # selection overlap at K=15 (Jaccard of selected candidate sets vs B5)
    jac = []
    for model in models:
        reps = sorted(T[(model, Ks[0], methods[0])])
        for K in Ks:
            for m in methods:
                js = []
                for r in reps:
                    A = set(T[(model, K, "B5")][r]["sel"]); B = set(T[(model, K, m)][r]["sel"])
                    js.append(len(A & B) / max(1, len(A | B)))
                mu, lo, hi = rc.mean_ci(js)
                jac.append(dict(model=model, K=K, method=m, jaccard_vs_B5=mu, ci_lo=lo, ci_hi=hi))
    write_csv(os.path.join(out, "jaccard_vs_B5.csv"), jac)
    if any(k.startswith("cs1crit:") for k in rows[0]):
        cont, cdiff = [], []
        cm = ["expected_coverage", "cvar_outage", "worst_case_coverage", "service_probability",
              "n1_achievable"]
        for model in models:
            reps = sorted(T[(model, Ks[0], methods[0])])
            cv = lambda K, m, met: np.array([T[(model, K, m)][r][f"cs1crit:{met}"] for r in reps])
            for K in Ks:
                for m in methods:
                    for met in cm:
                        mu, lo, hi = rc.mean_ci(cv(K, m, met))
                        cont.append(dict(model=model, K=K, method=m, metric=met, mean=mu,
                                         ci_lo=lo, ci_hi=hi, gauge_set="CS-v1 24 critical"))
                for m in PROPOSED:
                    for c in G1_BASE:
                        for met in PRIMARY:
                            d = cv(K, m, met) - cv(K, c, met)
                            mu, lo, hi = rc.mean_ci(d)
                            cdiff.append(dict(model=model, K=K, method=m, comparator=c, metric=met,
                                              mean_diff=mu, ci_lo=lo, ci_hi=hi,
                                              classification="inconclusive" if np.allclose(d, 0)
                                              else rc.classify(d, HIGHER[met])))
        write_csv(os.path.join(out, "continuity_cs1crit_summary.csv"), cont)
        write_csv(os.path.join(out, "continuity_cs1crit_paired.csv"), cdiff)
    with open(os.path.join(out, "g1_verdict.json"), "w") as f:
        json.dump(verdicts, f, indent=1)

    if not a.no_publish:
        tag = f"_{a.tag}" if a.tag else ""
        for sub_dir in ("figures", "tables"):
            os.makedirs(os.path.join(REV, sub_dir), exist_ok=True)
        for model in models:
            reps = sorted(T[(model, Ks[0], methods[0])])
            suf = tag + ("" if model == a.primary_model else f"_{model}")
            figure(T, model, reps, Ks, os.path.join(REV, "figures", f"figA_equal_budget{suf}"),
                   f", {cs_id}")
            table_b(T, model, reps, os.path.join(REV, "tables", f"tableB_equal_budget{suf}"), cs_id)
    for model, v in verdicts.items():
        print(model, "G1 overall:", v["overall"],
              {m: v["per_method"][m]["verdict"] for m in PROPOSED})


if __name__ == "__main__":
    main()
