"""Aggregate the WP2 sweep + convergence into CSVs, tables, Figure B and statistical_report.md.

Replication r is the unit of every headline CI (two-sided 95 % t over r = 0..9, or over
paired per-r differences).  Within-replication scenario bootstrap appears only as a
secondary, labelled quantity.  All numbers are geometric visibility (visibility_proxy).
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
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "src")))
import paths  # noqa: E402
REV = str(paths.OUT)   # tables/ and figures/ of a re-run are written here (default <repo>/reproduced)
sys.path.insert(0, os.path.join(HERE, "..", "common"))
sys.path.insert(0, HERE)
import rev_common as rc  # noqa: E402
from levels import LEVELS, NOMINAL_ALIASES  # noqa: E402

METHODS = ["B0", "B1", "B2", "B3", "B4", "B5", "B5n"]
BASE = ["B1", "B2", "B3", "B4"]
PROPOSED = ["B5", "B5n"]
METRICS = ["n_devices", "n_distinct_positions", "nominal_coverage", "expected_coverage",
           "worst_case_coverage", "cvar_outage", "expected_outage", "service_probability",
           "service_achievable", "n1_resilience", "n1_achievable"]
HIGHER = {"expected_coverage": True, "cvar_outage": False, "worst_case_coverage": True,
          "service_probability": True, "service_achievable": True, "n1_achievable": True,
          "expected_outage": False, "nominal_coverage": True, "n1_resilience": True}
ENDPOINTS = ["expected_coverage", "cvar_outage"]
CMP_METRICS = ["expected_coverage", "cvar_outage", "worst_case_coverage",
               "service_achievable", "n1_achievable"]
LEVEL_ORDER = list(LEVELS)
SUF = ""          # output filename suffix; "" = CS-v1 (unchanged), "_csv2" = CS-v2


def _suf(path):
    if not SUF:
        return path
    root, ext = os.path.splitext(path)
    return root + SUF + ext


def ci(x):
    return rc.mean_ci(np.asarray(x, dtype=np.float64))


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    d = a.mean() - b.mean()
    se = np.sqrt(va + vb)
    if se == 0:
        return d, d, d
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = rc.t975(int(np.floor(df))) * se
    return d, d - h, d + h


def kstr(k):
    return "own" if k == "own" else str(int(k))


def load(run_dir):
    rows = []
    docs = {}
    for p in sorted(glob.glob(os.path.join(run_dir, "*", "*", "r*.json"))):
        d = json.load(open(p))
        docs[(d["model"], d["level"], d["r"])] = d
        for row in d["rows"]:
            base = dict(model=d["model"], level=d["level"], factor=d["factor"],
                        value=d["value"], switched_off=d["switched_off"], arm=row["arm"],
                        method=row["method"], k=kstr(row["k"]), r=d["r"],
                        sel_seed=(d["sel_seed"] if row["arm"] == "matched" else d["nominal_sel_seed"]),
                        eval_seed=d["eval_seed"],
                        sel_config_hash=(d["sel_config_hash"] if row["arm"] == "matched"
                                         else d["nominal_sel_config_hash"]),
                        eval_config_hash=d["eval_config_hash"], level_hash=d["level_hash"],
                        selection_runtime_s=row["selection_runtime_s"],
                        selected=";".join(map(str, row["selected"])))
            for m in METRICS:
                base[m] = row["heldout"][m]
            if "heldout_crit24_SECONDARY" in row:
                for m in ["expected_coverage", "cvar_outage", "n1_achievable"]:
                    base["crit24_SECONDARY_" + m] = row["heldout_crit24_SECONDARY"][m]
            if "in_sample" in row:
                for m in ["expected_coverage", "cvar_outage", "worst_case_coverage",
                          "service_achievable", "n1_achievable"]:
                    base["insample_" + m] = row["in_sample"][m]
            rows.append(base)
            # the misspecified arm at nominal is the matched arm by definition; CS-v2 runs
            # store only the matched rows there, so alias them (flagged)
            if (d["level"] == "nominal" and row["arm"] == "matched"
                    and not any(x["arm"] == "misspecified" for x in d["rows"])):
                alias = dict(base, arm="misspecified", alias_of="matched")
                for kk in [kk for kk in alias if kk.startswith("insample_")]:
                    alias.pop(kk)
                rows.append(alias)
    return rows, docs


def index(rows):
    idx = defaultdict(dict)
    for r in rows:
        idx[(r["model"], r["level"], r["arm"], r["method"], r["k"])][r["r"]] = r
    return idx


def vec(idx, key, metric, reps):
    d = idx.get(key, {})
    if not all(r in d for r in reps):
        return None
    return np.array([d[r][metric] for r in reps], dtype=np.float64)


def write_csv(path, rows, fields=None):
    path = _suf(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        print("no rows for", path)
        return
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def fmt(m, lo, hi, nd=3):
    return f"{m:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="WP2-S001-main")
    ap.add_argument("--conv-id", default="WP2-C001-convergence")
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    global SUF
    SUF = a.suffix
    run_dir = os.path.join(HERE, "raw", a.run_id)
    rows, docs = load(run_dir)
    idx = index(rows)
    reps = sorted({r["r"] for r in rows})
    models = sorted({r["model"] for r in rows})
    out_md = []
    P = out_md.append

    # ---------------- independent_eval.csv ----------------
    fields = ["model", "level", "factor", "value", "switched_off", "arm", "method", "k", "r",
              "sel_seed", "eval_seed", "sel_config_hash", "eval_config_hash", "level_hash"] + \
        METRICS + ["insample_expected_coverage", "insample_cvar_outage",
                   "insample_worst_case_coverage", "insample_service_achievable",
                   "insample_n1_achievable", "selection_runtime_s", "selected"]
    extra_f = [k for k in ("crit24_SECONDARY_expected_coverage", "crit24_SECONDARY_cvar_outage",
                           "crit24_SECONDARY_n1_achievable", "alias_of") if any(k in r for r in rows)]
    fields = fields + extra_f
    write_csv(os.path.join(HERE, "independent_eval.csv"), rows, fields)

    # ---------------- seed_summary.csv ----------------
    summ = []
    groups = sorted({(r["model"], r["level"], r["arm"], r["method"], r["k"]) for r in rows},
                    key=lambda g: (g[0], LEVEL_ORDER.index(g[1]), g[2], METHODS.index(g[3]), g[4]))
    S = {}
    for g in groups:
        row = dict(model=g[0], level=g[1], factor=LEVELS[g[1]][0], value=LEVELS[g[1]][1],
                   switched_off=LEVELS[g[1]][3], arm=g[2], method=g[3], k=g[4],
                   n_reps=len(idx[g]))
        for m in METRICS + ["insample_expected_coverage", "insample_cvar_outage"]:
            v = vec(idx, g, m, reps) if m in next(iter(idx[g].values())) else None
            if v is None:
                continue
            mu, lo, hi = ci(v)
            row[m + "_mean"], row[m + "_sd"] = mu, float(v.std(ddof=1))
            row[m + "_ci_lo"], row[m + "_ci_hi"] = lo, hi
        row["selection_runtime_s_mean"] = float(np.mean([x["selection_runtime_s"] for x in idx[g].values()]))
        summ.append(row)
        S[g] = row
    write_csv(os.path.join(HERE, "seed_summary.csv"), summ,
              list(dict.fromkeys(k for r in summ for k in r)))

    # ---------------- sensitivity_results.csv (per-factor curves incl. nominal aliases) ----
    sens = []
    for model in models:
        for g in groups:
            if g[0] != model:
                continue
            lv = g[1]
            fac, val = LEVELS[lv][0], LEVELS[lv][1]
            targets = [(fac, val)]
            if lv == "nominal":
                targets = [(f, v) for f, v in NOMINAL_ALIASES.items()] + [("nominal", "submitted")]
            for f_, v_ in targets:
                s = S[g]
                sens.append(dict(model=model, factor=f_, value=v_, level=lv,
                                 nominal_alias=(lv == "nominal"), switched_off=LEVELS[lv][3],
                                 arm=g[2], method=g[3], k=g[4],
                                 **{kk: s[kk] for kk in s if kk.endswith(("_mean", "_ci_lo", "_ci_hi"))
                                    and kk.split("_mean")[0].split("_ci")[0] in
                                    ("expected_coverage", "cvar_outage", "worst_case_coverage",
                                     "service_achievable", "n1_achievable", "n_devices")}))
    write_csv(os.path.join(HERE, "sensitivity_results.csv"), sens,
              list(dict.fromkeys(k for r in sens for k in r)))

    # ---------------- confidence_intervals.csv (paired over r) ----------------
    cis = []

    def add_cmp(kind, model, level, arm, a_key, b_key, metric, label_a, label_b, note=""):
        va, vb = vec(idx, a_key, metric, reps), vec(idx, b_key, metric, reps)
        if va is None or vb is None:
            return None
        d = va - vb
        mu, lo, hi = ci(d)
        cls = rc.classify(d, HIGHER[metric])
        rec = dict(kind=kind, model=model, level=level, factor=LEVELS[level][0],
                   value=LEVELS[level][1], switched_off=LEVELS[level][3], arm=arm,
                   a=label_a, b=label_b, metric=metric, higher_is_better=HIGHER[metric],
                   mean_a=float(va.mean()), mean_b=float(vb.mean()), diff_mean=mu,
                   diff_ci_lo=lo, diff_ci_hi=hi, classification=cls, n_reps=len(d),
                   ci_unit="replication r (paired)", note=note)
        cis.append(rec)
        return rec

    for model in models:
        for level in LEVEL_ORDER:
            for arm in ("matched", "misspecified"):
                if (model, level, arm, "B5", "15") not in idx:
                    continue
                for k in ("10", "15", "20"):
                    for p in PROPOSED:
                        for b in BASE + (["B5"] if p == "B5n" else []):
                            for met in CMP_METRICS:
                                add_cmp("equal_K", model, level, arm, (model, level, arm, p, k),
                                        (model, level, arm, b, k), met, f"{p}@{k}", f"{b}@{k}")
                for p in PROPOSED:
                    for met in CMP_METRICS:
                        add_cmp("submitted_style", model, level, arm, (model, level, arm, p, "15"),
                                (model, level, arm, "B0", "own"), met, f"{p}@15", "B0@own(9)",
                                "unequal budget: 15 vs 9 devices (as in the original submission)")
                # in-sample optimism (matched arm only)
                if arm == "matched":
                    for meth in METHODS:
                        for k in (["own"] if meth == "B0" else ["10", "15", "20"]):
                            key = (model, level, arm, meth, k)
                            for met in ("expected_coverage", "cvar_outage"):
                                vi = vec(idx, key, "insample_" + met, reps)
                                vh = vec(idx, key, met, reps)
                                if vi is None:
                                    continue
                                d = vi - vh
                                mu, lo, hi = ci(d)
                                cis.append(dict(kind="insample_optimism", model=model, level=level,
                                                factor=LEVELS[level][0], value=LEVELS[level][1],
                                                switched_off=LEVELS[level][3], arm=arm,
                                                a=f"{meth}@{k} in-sample(S_sel=100)",
                                                b=f"{meth}@{k} held-out(S_eval=1000)", metric=met,
                                                higher_is_better=HIGHER[met], mean_a=float(vi.mean()),
                                                mean_b=float(vh.mean()), diff_mean=mu, diff_ci_lo=lo,
                                                diff_ci_hi=hi,
                                                classification=("optimistic" if (lo > 0 if HIGHER[met] else hi < 0)
                                                                else "pessimistic" if (hi < 0 if HIGHER[met] else lo > 0)
                                                                else "inconclusive"),
                                                n_reps=len(d), ci_unit="replication r (paired)",
                                                note="positive coverage / negative CVaR = in-sample looks better"))
                # misspecification cost: matched - misspecified, same eval scenarios
                if arm == "matched" and level != "nominal":
                    for meth in ["B3", "B4", "B5", "B5n"]:
                        for met in ENDPOINTS:
                            add_cmp("matched_minus_misspecified", model, level, "both",
                                    (model, level, "matched", meth, "15"),
                                    (model, level, "misspecified", meth, "15"), met,
                                    f"{meth}@15 matched", f"{meth}@15 misspecified",
                                    "paired: identical eval scenarios; selections differ")
    write_csv(os.path.join(HERE, "confidence_intervals.csv"), cis,
              list(dict.fromkeys(k for r in cis for k in r)))
    C = {(c["kind"], c["model"], c["level"], c["arm"], c["a"], c["b"], c["metric"]): c for c in cis}

    # ---------------- K=15 ranking + G2 ----------------
    model = "corrected"
    strongest = {}
    for met in ENDPOINTS:
        means = {b: S[(model, "nominal", "matched", b, "15")][met + "_mean"] for b in BASE}
        strongest[met] = (max if HIGHER[met] else min)(means, key=means.get)
    rank_rows, g2_rows = [], []
    for m_ in models:
        for level in LEVEL_ORDER:
            for arm in ("matched", "misspecified"):
                if (m_, level, arm, "B5", "15") not in S:
                    continue
                for met in ENDPOINTS:
                    means = {x: S[(m_, level, arm, x, "15")][met + "_mean"] for x in BASE + PROPOSED}
                    order = sorted(means, key=means.get, reverse=HIGHER[met])
                    best_base = (max if HIGHER[met] else min)({b: means[b] for b in BASE}, key=means.get)
                    rank_rows.append(dict(model=m_, level=level, factor=LEVELS[level][0],
                                          value=LEVELS[level][1], switched_off=LEVELS[level][3],
                                          arm=arm, metric=met, k=15,
                                          ordering=" > ".join(order) if HIGHER[met] else " < ".join(order),
                                          rank_B5=order.index("B5") + 1, rank_B5n=order.index("B5n") + 1,
                                          level_strongest_baseline=best_base,
                                          **{f"mean_{x}": means[x] for x in BASE + PROPOSED}))
                    for p in PROPOSED:
                        c = C[("equal_K", m_, level, arm, f"{p}@15", f"{strongest[met]}@15", met)]
                        c2 = C[("equal_K", m_, level, arm, f"{p}@15", f"{best_base}@15", met)]
                        g2_rows.append(dict(model=m_, level=level, factor=LEVELS[level][0],
                                            value=LEVELS[level][1], switched_off=LEVELS[level][3],
                                            arm=arm, metric=met, method=p,
                                            strongest_baseline_nominal=strongest[met],
                                            diff_mean=c["diff_mean"], diff_ci_lo=c["diff_ci_lo"],
                                            diff_ci_hi=c["diff_ci_hi"], sign=int(np.sign(c["diff_mean"])),
                                            classification=c["classification"],
                                            level_strongest_baseline=best_base,
                                            diff_vs_level_strongest=c2["diff_mean"],
                                            ci_lo_vs_level_strongest=c2["diff_ci_lo"],
                                            ci_hi_vs_level_strongest=c2["diff_ci_hi"],
                                            class_vs_level_strongest=c2["classification"]))
    os.makedirs(os.path.join(REV, "tables"), exist_ok=True)
    write_csv(os.path.join(REV, "tables", "sens_k15_ranking.csv"), rank_rows)
    write_csv(os.path.join(REV, "tables", "sens_g2_paired_diffs.csv"), g2_rows)

    G2 = {(g["model"], g["level"], g["arm"], g["metric"], g["method"]): g for g in g2_rows}
    g2_verdict = []
    for m_ in models:
        for arm in ("matched", "misspecified"):
            for met in ENDPOINTS:
                for p in PROPOSED:
                    nom = G2[(m_, "nominal", arm, met, p)]
                    test = [g for (mm, lv, ar, me, pp), g in G2.items() if mm == m_ and ar == arm
                            and me == met and pp == p and not g["switched_off"] and lv != "nominal"
                            and LEVELS[lv][0] != "only"]
                    flips = [g["level"] for g in test if g["sign"] != nom["sign"]]
                    sig_rev = [g["level"] for g in test if nom["classification"] != "inconclusive"
                               and g["classification"] not in ("inconclusive", nom["classification"])]
                    # if nominal is inconclusive, a CI-aware reversal is any significant class
                    if nom["classification"] == "inconclusive":
                        sig_rev = [g["level"] for g in test if g["classification"] != "inconclusive"]
                    lv_flip = [g["level"] for g in test
                               if np.sign(g["diff_vs_level_strongest"]) != np.sign(nom["diff_vs_level_strongest"])]
                    classes = sorted({g["classification"] for g in test} | {nom["classification"]})
                    g2_verdict.append(dict(
                        model=m_, arm=arm, metric=met, method=p, strongest_baseline=strongest[met],
                        nominal_diff=nom["diff_mean"], nominal_ci_lo=nom["diff_ci_lo"],
                        nominal_ci_hi=nom["diff_ci_hi"], nominal_class=nom["classification"],
                        n_levels_tested=len(test),
                        primary_G2=("HOLDS" if not flips else "LEVEL-DEPENDENT"),
                        sign_flip_levels=";".join(flips),
                        ci_aware_changes=";".join(sig_rev),
                        classes_seen=";".join(classes),
                        per_level_strongest_flip_levels=";".join(lv_flip)))
    write_csv(os.path.join(REV, "tables", "sens_g2_verdict.csv"), g2_verdict)

    # ---------------- dominance (fixed placements, misspecified arm) ----------------
    dom = []
    for m_ in models:
        for meth, k in (("B0", "own"), ("B5", "15"), ("B5n", "15"), ("B3", "15"), ("B4", "15")):
            for arm in ("misspecified", "matched"):
                for met in ENDPOINTS:
                    for ref_level, kind in (("nominal", "remove_one"), ("only_none", "only_one")):
                        ref = vec(idx, (m_, ref_level, arm, meth, k), met, reps)
                        if ref is None:
                            continue
                        for level in LEVEL_ORDER:
                            f = LEVELS[level][0]
                            if kind == "remove_one" and not (LEVELS[level][3] and f != "only"):
                                continue
                            if kind == "only_one" and not (f == "only" and level != "only_none"):
                                continue
                            v = vec(idx, (m_, level, arm, meth, k), met, reps)
                            if v is None:
                                continue
                            if kind == "remove_one":       # fragility attributable = off - nominal
                                d, lo, hi = welch(v, ref)
                            else:                          # loss caused by the source alone
                                d, lo, hi = welch(ref, v) if HIGHER[met] else welch(v, ref)
                            if kind == "remove_one" and not HIGHER[met]:
                                d, lo, hi = -d, -hi, -lo   # express as improvement (CVaR reduction)
                            dom.append(dict(model=m_, method=f"{meth}@{k}", arm=arm, metric=met,
                                            analysis=kind, level=level,
                                            source=(LEVELS[level][1] if f == "only" else f),
                                            fragility=d, ci_lo=lo, ci_hi=hi,
                                            level_mean=float(v.mean()), ref_mean=float(ref.mean()),
                                            ci_unit="replication r, Welch (levels use different scenario draws)",
                                            meaning=("improvement when this source is switched off from nominal"
                                                     if kind == "remove_one" else
                                                     "degradation vs no-disturbance when only this source is on")))
    write_csv(os.path.join(REV, "tables", "sens_dominance.csv"), dom)

    # ---------------- within-r scenario bootstrap (SECONDARY) ----------------
    boot = []
    rng = np.random.default_rng(12345)
    for m_ in models:
        for p in PROPOSED:
            b = strongest["expected_coverage"]
            for r in reps:
                f = os.path.join(run_dir, m_, "nominal", f"r{r}_outage.npz")
                if not os.path.exists(f):
                    continue
                z = np.load(f)
                oa = z[f"matched|{p}|15"].astype(float)
                ob = z[f"matched|{b}|15"].astype(float)
                n = len(oa)
                bs = rng.integers(0, n, size=(1000, n))
                dcov = ((24 - oa[bs]) / 24).mean(1) - ((24 - ob[bs]) / 24).mean(1)
                lo, hi = np.percentile(dcov, [2.5, 97.5])
                boot.append(dict(model=m_, level="nominal", arm="matched", a=f"{p}@15", b=f"{b}@15",
                                 metric="expected_coverage", r=r,
                                 point=float(((24 - oa) / 24).mean() - ((24 - ob) / 24).mean()),
                                 boot_ci_lo=float(lo), boot_ci_hi=float(hi),
                                 label="SECONDARY: within-replication scenario bootstrap, B=1000; "
                                       "NOT a headline CI"))
    if boot:
        write_csv(os.path.join(REV, "tables", "sens_within_rep_bootstrap_SECONDARY.csv"), boot)

    # ---------------- convergence ----------------
    conv_path = os.path.join(HERE, "raw", a.conv_id, "convergence.json")
    conv = json.load(open(conv_path)) if os.path.exists(conv_path) else None
    conv_rows = []
    if conv:
        for r_ in conv["part_a"]:
            conv_rows.append({k: v for k, v in r_.items()})
        for r_ in conv["part_b"]:
            d = dict(part=r_["part"], method=r_["method"], k=r_["k"], S_sel=r_["S_sel"],
                     S_eval=r_["S_eval"])
            for m in ("expected_coverage", "cvar_outage", "worst_case_coverage"):
                d["heldout_" + m] = r_["heldout"][m]
                d["insample_" + m] = r_["in_sample"][m]
                d["optimism_" + m] = r_["in_sample"][m] - r_["heldout"][m]
            ref = next(x for x in conv["part_b"] if x["method"] == r_["method"] and x["S_sel"] == 500)
            A, B = set(r_["selected"]), set(ref["selected"])
            d["jaccard_vs_Ssel500"] = len(A & B) / len(A | B)
            d["runtime_s"] = r_["runtime_s"]
            conv_rows.append(d)
        write_csv(os.path.join(REV, "tables", "sens_convergence.csv"), conv_rows,
                  list(dict.fromkeys(k for r in conv_rows for k in r)))

    # ---------------- Figure B ----------------
    make_figure(G2, strongest, models)

    # ---------------- statistical_report.md ----------------
    write_report(P, S, C, G2, g2_verdict, strongest, rank_rows, dom, conv, boot, docs, reps, a)
    extra_sections(P, idx, S, C, reps, strongest)
    with open(_suf(os.path.join(HERE, "statistical_report.md")), "w") as f:
        f.write("\n".join(out_md) + "\n")
    print("wrote outputs;", len(rows), "rows")


def make_figure(G2, strongest, models):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        print("matplotlib unavailable:", e)
        return
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    levels = [lv for lv in LEVEL_ORDER if LEVELS[lv][0] != "only"]
    labels = {"nominal": "nominal", "light_none": "light none", "light_harsh": "light harsh",
              "combined_low": "comb. low", "combined_high": "comb. high"}
    lab = []
    for lv in levels:
        if lv in labels:
            lab.append(labels[lv])
        else:
            f, v = lv.split("_")
            unit = {"pose": " m", "yaw": "°", "occ": "", "zone": "", "fail": ""}[f]
            lab.append(f"{ {'pose':'pose','yaw':'yaw','occ':'occl.','zone':'zone','fail':'fail'}[f]} {v}{unit}")
    col = {"B5": "#257de0", "B5n": "#f47230"}
    fig, axes = plt.subplots(2, 1, figsize=(7.16, 4.3), sharex=True)
    x = np.arange(len(levels))
    for ax, met in zip(axes, ENDPOINTS):
        for i, lv in enumerate(levels):
            if LEVELS[lv][3]:
                ax.axvspan(i - 0.5, i + 0.5, color="#efefef", zorder=0, lw=0)
        ax.axhline(0, color="#666666", lw=0.6, zorder=1)
        for j, p in enumerate(PROPOSED):
            for arm, off, mfc in (("matched", -0.2, None), ("misspecified", 0.2, "white")):
                xs, ys, lo, hi = [], [], [], []
                for i, lv in enumerate(levels):
                    g = G2.get(("corrected", lv, arm, met, p))
                    if g is None:
                        continue
                    xs.append(i + off + (j - 0.5) * 0.16)
                    ys.append(g["diff_mean"]); lo.append(g["diff_ci_lo"]); hi.append(g["diff_ci_hi"])
                ys, lo, hi = map(np.array, (ys, lo, hi))
                ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt="o" if p == "B5" else "s",
                            ms=3.2, color=col[p], mfc=mfc or col[p], mew=0.8, elinewidth=0.8,
                            capsize=1.5, lw=0, label=f"{p} {arm}", zorder=3)
        name = "Δ expected coverage" if met == "expected_coverage" else "Δ CVaR$_{0.2}$ outage (gauges)"
        better = "(>0: proposed better)" if HIGHER[met] else "(<0: proposed better)"
        ax.set_ylabel(f"{name}\nvs {strongest[met]} {better}", fontsize=6.5)
        ax.grid(axis="y", color="#e0e0e0", lw=0.4)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(ncol=4, fontsize=6, frameon=False, loc="upper center",
                   bbox_to_anchor=(0.5, 1.22))
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(lab, rotation=55, ha="right", rotation_mode="anchor", fontsize=6)
    cs_lab = {"": "CS-v1", "_csv3": "CS-v3", "_csv2_superseded": "CS-v2 SUPERSEDED (D19)"}.get(SUF, SUF)
    fig.text(0.01, 0.005, f"{cs_lab}; K = 15, corrected model, held-out S=1000; mean ± 95% t-CI over 10 paired "
             "replications. Shaded: switched-off levels. Geometric visibility (visibility_proxy), "
             "assumed magnitudes.", fontsize=5.5, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    os.makedirs(os.path.join(REV, "figures"), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(_suf(os.path.join(REV, "figures", f"figB_sensitivity.{ext}")), dpi=300)
    plt.close(fig)


def write_report(P, S, C, G2, g2_verdict, strongest, rank_rows, dom, conv, boot, docs, reps, a):
    def s(model, level, arm, meth, k, met, nd=3):
        x = S[(model, level, arm, meth, k)]
        return fmt(x[met + "_mean"], x[met + "_ci_lo"], x[met + "_ci_hi"], nd)

    def c(kind, model, level, arm, A, B, met, nd=3):
        x = C[(kind, model, level, arm, A, B, met)]
        return f"{fmt(x['diff_mean'], x['diff_ci_lo'], x['diff_ci_hi'], nd)} {x['classification']}"

    any_doc = next(iter(docs.values()))
    P("# WP2 statistical report (auto-generated by analyze.py)")
    P("")
    P(f"Run `{a.run_id}`, convergence `{a.conv_id}`. CS-v1 source hash `{any_doc['stamp']['cs_source_hash']}`, "
      f"git `{any_doc['stamp']['git_commit']}`. Replications r = {reps[0]}..{reps[-1]} (n = {len(reps)}). "
      "All CIs: two-sided 95 % t over replications (paired differences where stated). "
      "**All values are geometric visibility (p_source = visibility_proxy), not reading accuracy; "
      "magnitudes are assumed, so only relative comparisons are quotable.**")
    P("")
    P(f"Strongest baseline at nominal (K = 15, corrected, B1–B4): expected coverage → **{strongest['expected_coverage']}**, "
      f"CVaR → **{strongest['cvar_outage']}**.")
    P("")
    for model in ("corrected", "as_submitted"):
        if (model, "nominal", "matched", "B5", "15") not in S:
            continue
        P(f"## Nominal level, {model} model, held-out (K = 15 unless stated)")
        P("")
        P("| method | devices | expected coverage | CVaR_0.2 outage | worst-case | in-sample expected | in-sample CVaR |")
        P("|---|---|---|---|---|---|---|")
        for meth in METHODS:
            k = "own" if meth == "B0" else "15"
            x = S[(model, "nominal", "matched", meth, k)]
            P(f"| {meth}@{k} | {x['n_devices_mean']:.0f} | {s(model,'nominal','matched',meth,k,'expected_coverage')} | "
              f"{s(model,'nominal','matched',meth,k,'cvar_outage',2)} | {s(model,'nominal','matched',meth,k,'worst_case_coverage')} | "
              f"{s(model,'nominal','matched',meth,k,'insample_expected_coverage')} | {s(model,'nominal','matched',meth,k,'insample_cvar_outage',2)} |")
        P("")
        P("Submitted-style (unequal budget, as in the original submission) and equal-K paired differences, nominal:")
        P("")
        for p in PROPOSED:
            for met, nd in (("expected_coverage", 3), ("cvar_outage", 2)):
                P(f"- {p}@15 − B0@9, {met}: {c('submitted_style', model, 'nominal', 'matched', p+'@15', 'B0@own(9)', met, nd)}")
            for b in BASE:
                for met, nd in (("expected_coverage", 3), ("cvar_outage", 2)):
                    P(f"- {p}@15 − {b}@15, {met}: {c('equal_K', model, 'nominal', 'matched', p+'@15', b+'@15', met, nd)}")
        P("")
    P("## G2 verdicts (preregistration §8; operationalization WP2-D1)")
    P("")
    P("| model | arm | endpoint | method | vs | nominal diff [CI] class | primary G2 | sign flips at | CI-aware changes | flips vs per-level strongest |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    for g in g2_verdict:
        P(f"| {g['model']} | {g['arm']} | {g['metric']} | {g['method']} | {g['strongest_baseline']} | "
          f"{g['nominal_diff']:+.3f} [{g['nominal_ci_lo']:+.3f}, {g['nominal_ci_hi']:+.3f}] {g['nominal_class']} | "
          f"**{g['primary_G2']}** | {g['sign_flip_levels'] or '—'} | {g['ci_aware_changes'] or '—'} | "
          f"{g['per_level_strongest_flip_levels'] or '—'} |")
    P("")
    P("## K = 15 paired differences vs the nominal-strongest baseline, every level (corrected)")
    P("")
    P("| level | off? | arm | B5 Δexp | B5n Δexp | B5 ΔCVaR | B5n ΔCVaR |")
    P("|---|---|---|---|---|---|---|")
    for lv in LEVEL_ORDER:
        for arm in ("matched", "misspecified"):
            if ("corrected", lv, arm, "expected_coverage", "B5") not in G2:
                continue
            cells = []
            for met, nd in (("expected_coverage", 3), ("cvar_outage", 2)):
                for p in PROPOSED:
                    g = G2[("corrected", lv, arm, met, p)]
                    cells.append(f"{g['diff_mean']:+.{nd}f} [{g['diff_ci_lo']:+.{nd}f},{g['diff_ci_hi']:+.{nd}f}] {g['classification'][:5]}")
            P(f"| {lv} | {'yes' if LEVELS[lv][3] else ''} | {arm} | " + " | ".join(cells) + " |")
    P("")
    P("## K = 15 orderings per level (means; corrected and as_submitted, matched arm)")
    P("")
    P("| model | level | expected coverage (best→worst) | CVaR (best→worst) |")
    P("|---|---|---|---|")
    R = {(r["model"], r["level"], r["arm"], r["metric"]): r for r in rank_rows}
    for model in ("corrected", "as_submitted"):
        for lv in LEVEL_ORDER:
            if (model, lv, "matched", "expected_coverage") in R:
                P(f"| {model} | {lv} | {R[(model, lv, 'matched', 'expected_coverage')]['ordering']} | "
                  f"{R[(model, lv, 'matched', 'cvar_outage')]['ordering']} |")
    P("")
    P("## Dominant disturbance (fixed placements; Welch CI over replications)")
    P("")
    P("`only_one`: degradation versus the no-disturbance world when only that source is on "
      "(the submitted ablation's design). `remove_one`: improvement when that source is switched off "
      "from nominal. Coverage in fraction of critical gauges; CVaR in gauges.")
    P("")
    P("| model | placement | arm | analysis | source | Δ expected coverage [CI] | Δ CVaR [CI] |")
    P("|---|---|---|---|---|---|---|")
    D = defaultdict(dict)
    for d in dom:
        D[(d["model"], d["method"], d["arm"], d["analysis"], d["source"])][d["metric"]] = d
    for key in sorted(D, key=lambda k: (k[0], k[1], k[2], k[3])):
        if key[1] not in ("B0@own", "B5@15", "B5n@15"):
            continue
        e, v = D[key].get("expected_coverage"), D[key].get("cvar_outage")
        if e is None or v is None:
            continue
        P(f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {key[4]} | "
          f"{e['fragility']:.3f} [{e['ci_lo']:.3f}, {e['ci_hi']:.3f}] | {v['fragility']:.2f} [{v['ci_lo']:.2f}, {v['ci_hi']:.2f}] |")
    P("")
    if conv:
        P("## Convergence (r = 0, K = 15, corrected, nominal) — single replication, no CI")
        P("")
        P(f"Prefix nesting check: {conv['prefix_nesting_identical']}.")
        P("")
        P("Part A (S_sel = 100 selections, varying S_eval):")
        P("")
        P("| S_eval | " + " | ".join(f"{m} exp / CVaR" for m in METHODS) + " |")
        P("|---|" + "---|" * len(METHODS))
        A = {(r_["method"], r_["S_eval"]): r_ for r_ in conv["part_a"] if r_["part"] == "A_eval_count"}
        for se in sorted({k[1] for k in A}):
            P(f"| {se} | " + " | ".join(f"{A[(m, se)]['expected_coverage']:.3f} / {A[(m, se)]['cvar_outage']:.2f}"
                                       for m in METHODS) + " |")
        P("")
        P("Disjoint 1,000-scenario blocks of the 5,000 set (SECONDARY Monte-Carlo dispersion, sd over 5 blocks):")
        P("")
        for m in METHODS:
            bl_ = [r_ for r_ in conv["part_a"] if r_["part"] == "A_disjoint_block" and r_["method"] == m]
            e = np.array([b["expected_coverage"] for b in bl_]); v = np.array([b["cvar_outage"] for b in bl_])
            P(f"- {m}: expected {e.mean():.4f} (sd {e.std(ddof=1):.4f}), CVaR {v.mean():.3f} (sd {v.std(ddof=1):.3f})")
        P("")
        P("Part B (varying S_sel; held-out on 5,000; optimism = in-sample − held-out):")
        P("")
        P("| method | S_sel | held-out exp | in-sample exp | optimism exp | held-out CVaR | in-sample CVaR | optimism CVaR | Jaccard vs S_sel=500 | runtime s |")
        P("|---|---|---|---|---|---|---|---|---|---|")
        for r_ in sorted(conv["part_b"], key=lambda x: (METHODS.index(x["method"]), x["S_sel"])):
            ref = next(x for x in conv["part_b"] if x["method"] == r_["method"] and x["S_sel"] == 500)
            A_, B_ = set(r_["selected"]), set(ref["selected"])
            P(f"| {r_['method']} | {r_['S_sel']} | {r_['heldout']['expected_coverage']:.3f} | {r_['in_sample']['expected_coverage']:.3f} | "
              f"{r_['in_sample']['expected_coverage']-r_['heldout']['expected_coverage']:+.3f} | {r_['heldout']['cvar_outage']:.2f} | "
              f"{r_['in_sample']['cvar_outage']:.2f} | {r_['in_sample']['cvar_outage']-r_['heldout']['cvar_outage']:+.2f} | "
              f"{len(A_ & B_)/len(A_ | B_):.2f} | {r_['runtime_s']:.2f} |")
        P("")
    if boot:
        P("## SECONDARY: within-replication scenario bootstrap (not a headline CI)")
        P("")
        for b in boot:
            P(f"- {b['model']} r={b['r']} {b['a']}−{b['b']} expected coverage: {b['point']:+.4f} "
              f"[{b['boot_ci_lo']:+.4f}, {b['boot_ci_hi']:+.4f}]")
        P("")


def extra_sections(P, idx, S, C, reps, strongest):
    """Repair attributable per source, and classification counts across levels/K."""
    out = []
    P("## Fragility repaired per source (submitted ablation design, held-out)")
    P("")
    P("Per replication r: g_r = [proposed − reference] under `only_<source>` minus "
      "[proposed − reference] under `only_none`; mean ± 95 % t-CI over r. Within a level the two "
      "placements share scenarios (paired); levels are independent draws. Positive coverage / "
      "negative CVaR = the proposed plan repairs fragility caused by that source. Matched arm "
      "(each plan selected under the same only-source world, as in the submitted ablation).")
    P("")
    P("| model | proposed | reference | source | repaired Δ expected coverage [CI] | repaired Δ CVaR [CI] |")
    P("|---|---|---|---|---|---|")
    for model in ("as_submitted", "corrected"):
        for prop in ("B5", "B5n"):
            for ref, rk in (("B0", "own"), ("B1", "15"), ("B4", "15")):
                for src in ("pose", "occlusion", "lighting", "failure"):
                    cells = []
                    rec = dict(model=model, proposed=f"{prop}@15", reference=f"{ref}@{rk}", source=src)
                    for met in ENDPOINTS:
                        def v(level, m, k):
                            return vec(idx, (model, level, "matched", m, k), met, reps)
                        a1, b1, a0, b0 = v("only_" + src, prop, "15"), v("only_" + src, ref, rk), \
                            v("only_none", prop, "15"), v("only_none", ref, rk)
                        if any(x is None for x in (a1, b1, a0, b0)):
                            cells = None
                            break
                        g = (a1 - b1) - (a0 - b0)
                        mu, lo, hi = ci(g)
                        nd = 3 if met == "expected_coverage" else 2
                        cells.append(f"{mu:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]")
                        rec.update({f"{met}_repaired": mu, f"{met}_ci_lo": lo, f"{met}_ci_hi": hi})
                    if cells:
                        P(f"| {model} | {prop}@15 | {ref}@{rk} | {src} | {cells[0]} | {cells[1]} |")
                        out.append(rec)
    P("")
    write_csv(os.path.join(REV, "tables", "sens_repaired_per_source.csv"), out)

    P("## Classification counts over 14 levels: nominal + the 13 non-switched-off sensitivity levels (corrected)")
    P("")
    P("Counts of `better / inconclusive / worse` (paired CI over r) for proposed − baseline.")
    P("")
    P("| arm | K | comparison | Δ expected coverage b/i/w | Δ CVaR b/i/w |")
    P("|---|---|---|---|---|")
    cnt_rows = []
    lv_test = [lv for lv in LEVELS if not LEVELS[lv][3] and LEVELS[lv][0] != "only"]
    for arm in ("matched", "misspecified"):
        for k in ("10", "15", "20"):
            for p in PROPOSED:
                for b in BASE:
                    cells = []
                    rec = dict(arm=arm, k=k, a=p, b=b, n_levels=len(lv_test))
                    lvs = [lv for lv in lv_test
                           if ("equal_K", "corrected", lv, arm, f"{p}@{k}", f"{b}@{k}", "expected_coverage") in C]
                    rec["n_levels"] = len(lvs)
                    for met in ENDPOINTS:
                        cl = [C[("equal_K", "corrected", lv, arm, f"{p}@{k}", f"{b}@{k}", met)]["classification"]
                              for lv in lvs]
                        t = (cl.count("better"), cl.count("inconclusive"), cl.count("worse"))
                        cells.append("/".join(map(str, t)))
                        rec[met + "_better"], rec[met + "_inconclusive"], rec[met + "_worse"] = t
                    cnt_rows.append(rec)
                    P(f"| {arm} | {k} | {p} − {b} | {cells[0]} | {cells[1]} |")
    P("")
    write_csv(os.path.join(REV, "tables", "sens_classification_counts.csv"), cnt_rows)


if __name__ == "__main__":
    main()
