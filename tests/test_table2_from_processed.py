"""(c) The processed per-replication results reproduce Table I of the paper
(CS-v3, K = 15, d = 0.10 m, corrected model, held-out, mean and 95 % t-CI over
10 replications), both the generated CSV table and the values printed in the paper."""
import csv
import os
from collections import defaultdict

import numpy as np
import pytest

import rev_common as rc

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EB05 = os.path.join(ROOT, "results", "equal_budget", "EB05-CSv3-d10")
TABLE = os.path.join(ROOT, "results", "tables", "tableB_equal_budget_CSv3_d10.csv")
METRICS = ["expected_coverage", "cvar_outage", "worst_case_coverage", "service_probability",
           "n1_achievable"]

# Table I as printed (mean [95% CI]); E[cov] and CIs to 3 d.p., CVaR to 2 d.p.,
# worst-case and service probability means to 3 d.p.
PAPER = {
    "B0": dict(dev=9, cov=(0.821, 0.819, 0.824), cvar=(12.34, 12.13, 12.55), worst=0.143, svc=0.046),
    "B1": dict(dev=15, cov=(0.925, 0.923, 0.927), cvar=(6.62, 6.40, 6.84), worst=0.343, svc=0.301),
    "B2": dict(dev=15, cov=(0.939, 0.937, 0.941), cvar=(6.05, 5.81, 6.29), worst=0.371, svc=0.397),
    "B3": dict(dev=15, cov=(0.955, 0.951, 0.958), cvar=(5.17, 4.76, 5.58), worst=0.368, svc=0.591),
    "B4": dict(dev=15, cov=(0.951, 0.946, 0.956), cvar=(5.19, 4.83, 5.55), worst=0.368, svc=0.533),
    "B5": dict(dev=15, cov=(0.947, 0.944, 0.951), cvar=(5.48, 5.22, 5.74), worst=0.357, svc=0.503),
    "B5n": dict(dev=15, cov=(0.952, 0.948, 0.956), cvar=(5.45, 5.08, 5.82), worst=0.343, svc=0.578),
    "B6": dict(dev=15, cov=(0.933, 0.923, 0.944), cvar=(6.10, 5.67, 6.53), worst=0.368, svc=0.389),
    "RND": dict(dev=15, cov=(0.488, 0.436, 0.540), cvar=(18.25, 17.32, 19.18), worst=0.114, svc=0.000),
}


@pytest.fixture(scope="module")
def per_rep():
    v = defaultdict(dict)
    with open(os.path.join(EB05, "processed", "independent_eval.csv")) as f:
        for row in csv.DictReader(f):
            if row["model"] == "corrected" and row["K"] == "15" and row["split"] == "heldout":
                v[(row["method"], row["metric"])][int(row["r"])] = float(row["value"])
    return v


def _ci(per_rep, m, met):
    d = per_rep[(m, met)]
    assert sorted(d) == list(range(10))
    return rc.mean_ci(np.array([d[r] for r in range(10)]))


def test_generated_table_matches_processed(per_rep):
    with open(TABLE) as f:
        rows = {r["method"]: r for r in csv.DictReader(f) if r["K"] == "15" and r["model"] == "corrected"}
    assert set(rows) == set(PAPER)
    for m, row in rows.items():
        for met in METRICS:
            mu, lo, hi = _ci(per_rep, m, met)
            for val, key in ((mu, met), (lo, met + "_lo"), (hi, met + "_hi")):
                assert abs(round(val, 4) - float(row[key])) < 1e-9, (m, key)


@pytest.mark.parametrize("m", list(PAPER))
def test_paper_table_ii(per_rep, m):
    p = PAPER[m]
    assert round(np.mean(list(per_rep[(m, "n_devices")].values()))) == p["dev"]
    cov = _ci(per_rep, m, "expected_coverage")
    cvar = _ci(per_rep, m, "cvar_outage")
    assert tuple(round(x, 3) for x in cov) == p["cov"]
    assert tuple(round(x, 2) for x in cvar) == p["cvar"]
    assert round(_ci(per_rep, m, "worst_case_coverage")[0], 3) == p["worst"]
    assert round(_ci(per_rep, m, "service_probability")[0], 3) == p["svc"]
