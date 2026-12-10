"""Compare re-generated CSV tables with the shipped ones, cell by cell.

    python tools/compare_tables.py reproduced/tables results/tables

Numeric cells are compared with a relative tolerance of 1e-9. Columns that measure
wall-clock time or memory (runtime, seconds, memory, rss) are expected to differ and
are reported separately. Only files present in both directories are compared.
"""
import csv
import math
import os
import sys

TIMING = ("runtime", "seconds", "_s", "memory", "rss", "time")


def _num(x):
    try:
        return float(x)
    except ValueError:
        return None


def compare(a, b):
    with open(a) as fa, open(b) as fb:
        ra, rb = list(csv.reader(fa)), list(csv.reader(fb))
    if not ra or not rb or ra[0] != rb[0]:
        return "header differs", set()
    if len(ra) != len(rb):
        return f"row count differs ({len(ra) - 1} vs {len(rb) - 1})", set()
    hdr = ra[0]
    bad = set()
    for x, y in zip(ra[1:], rb[1:]):
        for h, u, v in zip(hdr, x, y):
            if u == v:
                continue
            fu, fv = _num(u), _num(v)
            if fu is not None and fv is not None and math.isclose(fu, fv, rel_tol=1e-9, abs_tol=1e-12):
                continue
            bad.add(h)
    return None, bad


def main(new_dir, ref_dir):
    names = sorted(set(os.listdir(new_dir)) & set(os.listdir(ref_dir)))
    names = [n for n in names if n.endswith(".csv")]
    if not names:
        print("no common CSV files")
        return 1
    status = 0
    for n in names:
        err, bad = compare(os.path.join(new_dir, n), os.path.join(ref_dir, n))
        timing = {c for c in bad if any(t in c.lower() for t in TIMING)}
        other = bad - timing
        if err or other:
            status = 1
            print(f"DIFF      {n}: {err or 'columns ' + ', '.join(sorted(other))}")
        elif timing:
            print(f"SAME*     {n} (timing columns differ: {', '.join(sorted(timing))})")
        else:
            print(f"IDENTICAL {n}")
    return status


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
