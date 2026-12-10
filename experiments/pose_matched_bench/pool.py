"""ORC-D12 POST-HOC summary: frame-level success pooled by envelope prediction, per capture, at facility size and at
bench resolution. Frames cluster within targets, so the Wilson intervals here are optimistic and are not quoted in the
manuscript.  Writes processed_pooled.json.

    python3 pool.py
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results", "pose_matched_bench")  # processed outputs (public layout)
RUNS = {"run1": "processed", "run2": "processed_b", "run3": "processed_c",
        "run1_native": "processed_native", "run2_native": "processed_b_native", "run3_native": "processed_c_native"}


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(c - h, 2), round(c + h, 2)]


def main():
    out = {}
    for name, d in RUNS.items():
        S = json.load(open(os.path.join(RES, d, "summary.json")))
        pred = {t["target_id"]: t["prediction"] for t in S["per_target"]}
        rows = [json.loads(l) for l in open(os.path.join(RES, d, "per_image.jsonl"))]
        out[name] = {}
        for p in ("success", "failure"):
            x = [r["ok_5pct"] for r in rows if pred[r["target_id"]] == p]
            out[name][p] = dict(k=sum(x), n=len(x), frac=round(sum(x) / len(x), 3), wilson=wilson(sum(x), len(x)),
                                targets_ge_0p8=sum(t["success_5pct"] >= 0.8 for t in S["per_target"] if t["prediction"] == p))
    out["_label"] = "POST HOC pooled frame fractions; frames cluster within targets"
    json.dump(out, open(os.path.join(RES, "processed_pooled.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("_")}, indent=0)[:800])


if __name__ == "__main__":
    main()
