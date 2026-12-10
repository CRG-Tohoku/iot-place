"""RestrictedEval == rev_common.evaluate on the full chunked tensor (CS-v1, r=0)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common")); sys.path.insert(0, HERE)
import rev_common as rc, baselines as bl
from eval_restricted import RestrictedEval, scenario_tensor_cols
sc = rc.load_scene_cs_v1(); ach = rc.achievable_gauges(sc)
Ps = rc.scenario_tensor(sc, rc.make_config(1000, 100), "corrected")
cfg = rc.make_config(2000, 1000)
Pe = rc.scenario_tensor_chunked(sc, cfg, "corrected")
sels = [bl.select(m, 15, sc, Ps) for m in ("B1", "B3", "B5")] + [bl.select("B5", 30, sc, Ps)]
R = RestrictedEval(sc, cfg, "corrected", sels)
ok = np.array_equal(R.P, Pe[:, R.cols, :])
print("tensor columns bit-identical:", ok)
for s in sels:
    a = rc.evaluate(Pe, s, sc, achievable_idx=ach); b = R.evaluate(s, achievable_idx=ach)
    same = all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in a)
    ok &= same
    print(len(s), "metrics identical:", same)
print("ALL PASS" if ok else "FAIL")
