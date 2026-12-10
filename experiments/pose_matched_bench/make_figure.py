"""ORC-D12: compact supplementary figure, dial crops of the three pose-matched captures.

Rows: run 1, run 2 and run 3 at bench resolution, then run 3 area-downsampled to the target's facility case size
(nearest-neighbour upsampled for display). Columns: targets T01-T10. Each crop is the frame with the median needle
value of its target. Bench images of one gauge; not facility images.
    CSG_READER_ROOT=<reader package> python -I -B make_figure.py --dataset-root <bench dataset root>   (needs the bench images)
"""
import argparse
import collections
import json
import os
import sys

import numpy as np

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results", "pose_matched_bench")  # processed outputs (public layout)
RUNS = [("pose_matched_2026-12-03", "processed"), ("pose_matched_2026-12-03b", "processed_b"),
        ("pose_matched_2026-12-03c", "processed_c")]
OUT = os.path.join(RES, "figS_pose_matched.png")


sys.path.insert(0, os.environ.get("CSG_READER_ROOT", ""))  # in-house reader package (not distributed)
from csg.perception.dualcr5 import undistort  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", required=True)
    a = ap.parse_args()
    C, T, LW = 200, 10, 150
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 26)
    sheet = Image.new("RGB", (LW + T * C, 40 + 4 * C), "white")
    d = ImageDraw.Draw(sheet)
    crops = []
    for j, (ds, proc) in enumerate(RUNS):
        m = {json.loads(l)["file"]: json.loads(l) for l in open(os.path.join(a.dataset_root, ds, "manifest.jsonl"))}
        by = collections.defaultdict(list)
        for l in open(os.path.join(RES, proc, "per_image.jsonl")):
            r = json.loads(l)
            by[r["target_id"]].append(r)
        for i, t in enumerate(sorted(by)):
            v = sorted(by[t], key=lambda r: r["value_mpa"])
            r = v[len(v) // 2]
            im = Image.open(os.path.join(a.dataset_root, ds, r["file"])).convert("RGB")
            cx, cy = m[r["file"]]["dial_center_px"]
            box = (cx - C // 2, cy - C // 2, cx + C // 2, cy + C // 2)
            sheet.paste(im.crop(box), (LW + i * C, 40 + j * C))
            if j == 2:
                # what the reader saw: undistorted greyscale at full resolution, then BOX-downsampled by s
                s = r["scale"]
                g = undistort(np.asarray(im.convert("L"), float))
                sm = Image.fromarray(g.astype(np.float32), mode="F").resize((max(1, round(640 * s)), max(1, round(480 * s))), Image.BOX)
                sm = Image.fromarray(np.clip(np.asarray(sm), 0, 255).astype(np.uint8)).resize((640, 480), Image.NEAREST).convert("RGB")
                sheet.paste(sm.crop(box), (LW + i * C, 40 + 3 * C))
            if j == 0:
                d.text((LW + i * C + 70, 5), t, fill="black", font=font)
    for j, lab in enumerate(["Run 1", "Run 2", "Run 3", "Run 3,\nfacility\nsize"]):
        d.multiline_text((8, 40 + j * C + 60), lab, fill="black", font=font)
    sheet.save(OUT)
    print(OUT, sheet.size)


if __name__ == "__main__":
    main()
