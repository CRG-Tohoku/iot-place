"""ORC-D12 analysis: read a pose-matched bench capture at each target's facility pixel size and score the envelope.

For every captured frame the bench geometry (distance, viewing angle, projected case diameter) is recomputed from
the manifest kinematics with the same function as the bench study (analyze_bench.geometry). The frame is then
area-downsampled by s = target case_px / bench case_px (run_downsample_reader.py convention) and read by the
FROZEN reader (tip variant). Success = |error| <= 5% FS.

Per target: success fraction with a Wilson 95% interval, the envelope prediction fixed in targets.csv, and
agreement (prediction "success" <=> fraction >= 0.8). Frames whose bench angle differs from the target angle by
more than --angle-tol degrees are reported but excluded from the primary outcome.

Labels: bench reproduction of facility view geometry (angle and pixel size) on one gauge with oracle localisation.
Facility occlusion, background and lighting are not reproduced. Not a facility image.

NOT RUNNABLE FROM THIS REPOSITORY ALONE: it needs the in-house needle reader (csg.perception) and the bench-study
helpers analyze_bench.py / run_downsample_reader.py, plus the bench images; all are available from the corresponding
author on request. Its outputs are shipped in results/pose_matched_bench/.
    python -I -B analyze.py --data <pose_matched_capture> --out <dir> [--native]
Pose names in the capture manifest must equal the target ids (T01..T10), or pass --pose-map pose=Txx ...
"""
import argparse
import csv
import json
import math
import pathlib
import sys

import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "real_image_validation"))
from analyze_bench import geometry  # noqa: E402
from run_downsample_reader import CALIB, scaled_K  # noqa: E402  (imports the frozen reader)
from csg.perception.dualcr5 import cam_to_world, dial_dict, undistort  # noqa: E402
from csg.perception.gauge_reader import read_gauge  # noqa: E402

TOL_5 = 0.05            # MPa, 5% of the 0-1 MPa full scale
SUCCESS_RATE = 0.8      # the envelope's own success criterion


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=pathlib.Path)
    ap.add_argument("--targets", type=pathlib.Path, default=HERE / "targets.csv")
    ap.add_argument("--out", type=pathlib.Path, default=HERE / "processed")
    ap.add_argument("--angle-tol", type=float, default=5.0)
    ap.add_argument("--pose-map", nargs="*", default=[], help="pose=Txx pairs (smoke tests only)")
    ap.add_argument("--native", action="store_true",
                    help="POST-HOC DIAGNOSTIC: read at bench resolution (s = 1), not the facility pixel size")
    ap.add_argument("--limit", type=int, default=0, help="read at most N frames (smoke tests only)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    targets = {r["target_id"]: r for r in csv.DictReader(open(a.targets))}
    pmap = dict(x.split("=", 1) for x in a.pose_map)
    calib = json.load(open(CALIB))
    rows = []
    for i, line in enumerate(open(a.data / "manifest.jsonl")):
        if a.limit and i >= a.limit:
            break
        m = json.loads(line)
        tid = pmap.get(m["pose"], m["pose"])
        if tid not in targets:
            continue
        t = targets[tid]
        g = geometry(m)
        s = 1.0 if a.native else float(t["case_px"]) / g["case_px"]
        full = undistort(np.asarray(Image.open(a.data / m["file"]).convert("L"), float))
        W, H = max(1, round(640 * s)), max(1, round(480 * s))
        img = np.asarray(Image.fromarray(full.astype(np.float32), mode="F").resize((W, H), Image.BOX), float)
        o = read_gauge(img, cam_to_world(m["q_camera_deg"]), scaled_K(s), dial_dict(m["q_gauge_deg"], calib),
                       angle0=0.0, span=calib["span_deg"], tip_check=True)
        err = None if not o["visible"] else float(o["v_hat_clipped"] - m["value_mpa"])
        rows.append(dict(file=m["file"], pose=m["pose"], target_id=tid, light=m.get("light"), value_mpa=m["value_mpa"],
                         bench_angle_deg=g["view_angle_deg"], bench_case_px=g["case_px"], scale=s,
                         target_angle_deg=float(t["view_angle_deg"]), target_case_px=float(t["case_px"]),
                         angle_mismatch_deg=abs(g["view_angle_deg"] - float(t["view_angle_deg"])),
                         visible=bool(o["visible"]), err=err, ok_5pct=bool(err is not None and abs(err) <= TOL_5)))
    with open(a.out / "per_image.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    per_t, agree = [], []
    for tid, t in targets.items():
        rs = [r for r in rows if r["target_id"] == tid]
        prim = [r for r in rs if r["angle_mismatch_deg"] <= a.angle_tol]
        k, n = sum(r["ok_5pct"] for r in prim), len(prim)
        lo, hi = wilson(k, n)
        frac = k / n if n else float("nan")
        observed = None if not n else ("success" if frac >= SUCCESS_RATE else "failure")
        ok = None if observed is None else observed == t["prediction_5pct"]
        if ok is not None:
            agree.append(ok)
        per_t.append(dict(target_id=tid, stratum=t["stratum"], prediction=t["prediction_5pct"],
                          target_angle_deg=float(t["view_angle_deg"]), target_case_px=float(t["case_px"]),
                          n_frames=len(rs), n_primary=n, success_5pct=frac, ci95=[lo, hi], observed=observed,
                          agrees=ok, median_angle_mismatch_deg=float(np.median([r["angle_mismatch_deg"] for r in rs])) if rs else None))
    k, n = sum(agree), len(agree)
    summ = dict(label="bench reproduction of facility view geometry (angle, pixel size); one gauge; oracle localisation; "
                      "facility occlusion/background/lighting not reproduced; not facility images; "
                      "DEVIATION: blackout-cloth background (envelope fitted on session-1 open background)",
                data=str(a.data.name), angle_tol_deg=a.angle_tol, success_rate_criterion=SUCCESS_RATE,
                n_targets_scored=n, agreement=(k / n if n else None), agreement_ci95=list(wilson(k, n)),
                per_target=per_t, smoke=bool(a.pose_map or a.limit),
                native_diagnostic=bool(a.native))
    json.dump(summ, open(a.out / "summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
