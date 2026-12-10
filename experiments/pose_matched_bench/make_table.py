"""ORC-D12: supplementary table of the three pose-matched captures (generated; do not edit the .tex by hand).

    python3 make_table.py   ->  ../../manuscript/generated/table_pose_matched.tex
"""
import json
import math
import os
from decimal import ROUND_HALF_UP, Decimal

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results", "pose_matched_bench")  # processed outputs (public layout)
RUNS = ["processed", "processed_b", "processed_c"]
OUT = os.path.join(RES, "table_pose_matched.tex")


def r1(x):
    return str(Decimal(str(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def k12(t):
    return "--" if t["n_primary"] == 0 else "%d/%d" % (round(t["success_5pct"] * t["n_primary"]), t["n_primary"])


def main():
    S = [json.load(open(os.path.join(RES, d, "summary.json"))) for d in RUNS]
    N = json.load(open(os.path.join(RES, "processed_c_native", "summary.json")))
    lines = [r"\begin{tabular}{@{}lrrlcccc@{}}", r"\toprule",
             r"Target & Angle ($^\circ$) & Case (px) & Envelope & Run 1 & Run 2 & Run 3 & Run 3, bench px \\", r"\midrule"]
    for i, t in enumerate(S[0]["per_target"]):
        cells = []
        for s in S:
            u = s["per_target"][i]
            cells.append(k12(u) + ("" if u["agrees"] else r"$^{\times}$"))
        lines.append("%s & %s & %s & %s & %s & %s & %s & %s \\\\" % (
            t["target_id"], r1(t["target_angle_deg"]), r1(t["target_case_px"]),
            "readable" if t["prediction"] == "success" else "unreadable", *cells, k12(N["per_target"][i])))
    lines += [r"\midrule",
              r"\multicolumn{4}{@{}l}{Targets agreeing with the envelope} & %s & %s & %s & \\" % tuple(
                  "%d/10" % sum(u["agrees"] for u in s["per_target"]) for s in S),
              r"\multicolumn{4}{@{}l}{\quad Wilson 95\%% interval} & %s & %s & %s & \\" % tuple(
                  "[%.2f, %.2f]" % wilson(sum(u["agrees"] for u in s["per_target"]), 10) for s in S),
              r"\bottomrule", r"\end{tabular}"]
    open(OUT, "w").write("\n".join(lines) + "\n")
    print(open(OUT).read())


if __name__ == "__main__":
    main()
