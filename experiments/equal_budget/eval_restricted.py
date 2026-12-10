"""Held-out evaluation restricted to the columns that are actually needed.

On large candidate sets (CS-v3: 13,574 poses) the full evaluation tensor
(1000 x n_cand x 30 float32) is ~1.6 GB per replication.  Scenario draws depend
on the FULL candidate set (per-candidate random arrays and zone labels), so the
scenarios must still be generated for all candidates; this helper does that in
chunks of scenarios (exactly as rev_common.scenario_tensor_chunked) and keeps
only the columns in `cols`.  The values are bit-identical to
scenario_tensor_chunked(...)[:, cols, :] (validated in validate_eval_restricted.py).
"""
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "common")))
import rev_common as rc  # noqa: E402


def scenario_tensor_cols(scene, cfg, model, cols, chunk=50, dtype=np.float32):
    from reliability import base_probability
    from reliability_selection import build_scenario_tensor
    cols = np.asarray(cols, dtype=np.int64)
    S = int(cfg.n_scenarios)
    out = np.empty((S, len(cols), scene.n_gauges), dtype=dtype)
    P_base, _ = base_probability(scene.V)
    for a in range(0, S, chunk):
        b = min(S, a + chunk)
        scen = rc._generate_range(cfg, scene, model, a, b)
        out[a:b] = build_scenario_tensor(P_base, scen, cfg)[:, cols, :].astype(dtype, copy=False)
        del scen
    return out


class RestrictedEval:
    """Evaluate many selections against one restricted held-out tensor."""

    def __init__(self, scene, cfg, model, selections, chunk=50):
        cols = sorted({int(i) for s in selections for i in s})
        self.cols = np.array(cols, dtype=np.int64)
        self.pos = {c: j for j, c in enumerate(cols)}
        self.P = scenario_tensor_cols(scene, cfg, model, self.cols, chunk=chunk)
        self.view = SimpleNamespace(V=scene.V[self.cols], pos_ids=scene.pos_ids[self.cols],
                                    crit_idx=scene.crit_idx)

    def evaluate(self, sel, crit_idx=None, achievable_idx=None):
        local = [self.pos[int(i)] for i in sel]
        return rc.evaluate(self.P, local, self.view, crit_idx=crit_idx,
                           achievable_idx=achievable_idx)
