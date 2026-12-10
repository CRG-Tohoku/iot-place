"""Fig. 3 (c, d) of the paper: held-out expected coverage of the 28 reachable gauges against the budget K for
ExpectedGreedy (B3) plans selected on V and scored on V, the same plans scored on V^px, and plans selected and
scored on V^px, at 480 and 1080 px image height (CS-v3, d = 0.10 m, mean over 10 replications; shaded: 95% CI of
the V^px-selected plan). Gauges unreachable under V^px count as uncovered, so V^px values over the n_crit_Vpx
reachable gauges are rescaled by n_crit_Vpx / 28.

    python tools/plot_fig3cd.py            # writes reproduced/figures/fig3cd_resolution.png
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "results", "tables", "px_heldout_metrics.csv")
N_ALL = 28.0


def main():
    rows = [r for r in csv.DictReader(open(SRC)) if r["cs_id"] == "CS-v3" and r["method"] == "B3"]
    fig, axs = plt.subplots(1, 2, figsize=(5.0, 2.0), sharey=True)
    for ax, H in zip(axs, ("480", "1080")):
        def series(arm, col, rescale):
            sel = sorted([r for r in rows if r["H"] == H and r["arm"] == arm], key=lambda r: int(r["K"]))
            f = [float(r["n_crit_Vpx"]) / N_ALL if rescale else 1.0 for r in sel]
            y = [float(r[col]) * g for r, g in zip(sel, f)]
            band = None
            if sel and sel[0].get(col + "_lo"):
                band = ([float(r[col + "_lo"]) * g for r, g in zip(sel, f)],
                        [float(r[col + "_hi"]) * g for r, g in zip(sel, f)])
            return [int(r["K"]) for r in sel], y, band
        for arm, col, rs, lab, c, mk, ls in (
                ("sel_on_V", "V_expected_coverage", False, "selected on V, scored on V", "#7f7f7f", "s", "--"),
                ("sel_on_V", "Vpx_expected_coverage_on_Vcrit", False, "selected on V, scored on V^px", "#d62728", "v", "-"),
                ("sel_on_Vpx", "Vpx_expected_coverage", True, "selected on V^px, scored on V^px", "#1f77b4", "o", "-")):
            K, y, band = series(arm, col, rs)
            ax.plot(K, y, ls=ls, marker=mk, ms=3, lw=0.9, color=c, label=lab)
            if band:
                ax.fill_between(K, band[0], band[1], color=c, alpha=0.2, lw=0)
        n = float(next(r for r in rows if r["H"] == H and r["arm"] == "sel_on_Vpx")["n_crit_Vpx"])
        ax.axhline(n / N_ALL, color="k", lw=0.6, ls=":")
        ax.set_title("%s px image height" % H, fontsize=8)
        ax.set_xticks([10, 15, 20, 30])
        ax.set_xlabel("Budget K (cameras)")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3, lw=0.4)
    axs[0].set_ylabel("Expected coverage (28 gauges)")
    axs[1].legend(fontsize=5, loc="lower right")
    out = os.path.join(ROOT, "reproduced", "figures")
    os.makedirs(out, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3cd_resolution.png"), dpi=200)
    for r in rows:
        if r["K"] == "15" and r["arm"] == "sel_on_V":
            print("H=%s K=15 selected on V: %.3f under V, %.3f under V^px (28 gauges)"
                  % (r["H"], float(r["V_expected_coverage"]), float(r["Vpx_expected_coverage_on_Vcrit"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
