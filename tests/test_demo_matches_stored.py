"""(b) The demo's replication r = 0 reproduces the stored per-replication values of run
EB05-CSv3-d10 (CS-v3, K = 15, d = 0.10 m) for ExpectedGreedy to 1e-9, and the stored
ORC-P1 values (PX02-CSv3, V^px at 480 px) for the ExpectedGreedy plans.

Runtime: about 2-4 minutes on one CPU core (one selection tensor, S_sel = 100, and the
held-out tensor, S_eval = 1000, generated for all 13,574 candidates)."""
import csv
import json
import os

import pytest

import demo

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EB05 = os.path.join(ROOT, "results", "equal_budget", "EB05-CSv3-d10")
PX02 = os.path.join(ROOT, "results", "px_sensitivity", "PX02-CSv3")
TOL = 1e-9


def _stored_heldout(method, r=0, K=15):
    out = {}
    with open(os.path.join(EB05, "processed", "independent_eval.csv")) as f:
        for row in csv.DictReader(f):
            if (row["model"], row["cs_id"], row["r"], row["K"], row["method"], row["split"]) == \
                    ("corrected", "CS-v3", str(r), str(K), method, "heldout"):
                out[row["metric"]] = float(row["value"])
    assert out, "stored row not found"
    return out


@pytest.fixture(scope="module")
def run():
    scene = demo.load_scene()
    Ps = demo.selection_tensor(scene)
    sel = demo.select(scene, Ps, ["B3"])["B3"][0]
    ev = demo.heldout(scene, {"B3": sel}, s_eval=1000)["B3"]
    px = demo.px_check(scene, Ps, sel, s_eval=1000)
    return sel, ev, px


def test_expected_greedy_selection_matches_stored(run):
    sel, _, _ = run
    with open(os.path.join(EB05, "raw", "corrected", "r0", "K15_B3.json")) as f:
        stored = json.load(f)
    assert sel == stored["selected_candidate_indices"]


def test_expected_greedy_heldout_metrics_match_stored(run):
    _, ev, _ = run
    stored = _stored_heldout("B3")
    checked = [k for k in stored if k in ev]
    assert {"expected_coverage", "cvar_outage", "worst_case_coverage", "service_probability",
            "n1_achievable"} <= set(checked)
    for k in checked:
        assert abs(float(ev[k]) - stored[k]) <= TOL, (k, ev[k], stored[k])


def test_expected_greedy_vpx_matches_stored(run):
    _, _, px = run
    with open(os.path.join(PX02, "raw", "CS-v3", "r0.json")) as f:
        recs = [x for x in json.load(f) if x["H"] == 480 and x["K"] == 15 and x["method"] == "B3"]
    arms = {"sel_on_V": "selected on V, scored under V^px",
            "sel_on_Vpx": "selected on V^px, scored under V^px"}
    assert len(recs) == 2
    for rec in recs:
        mine = px[arms[rec["arm"]]]
        assert mine["selection"] == [int(x) for x in mine["selection"]]
        for k, v in rec["heldout_Vpx"].items():
            assert abs(float(mine[k]) - float(v)) <= TOL, (rec["arm"], k, mine[k], v)
