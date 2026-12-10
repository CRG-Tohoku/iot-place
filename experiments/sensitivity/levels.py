"""Sensitivity levels of docs/PREREGISTRATION.md section 6 (WP2).

Each level is a dict of overrides on rev_common.NOMINAL_UNCERTAINTY.  Levels
that coincide with the submitted magnitude (pose 0.02, yaw 2, occlusion 0.05,
zone 0.05, failure 0.02, submitted lighting) are the single ``nominal`` level
and are expanded as aliases only at analysis time.
"""
NONE_LIGHT = (("nominal", 1.0),)
SUBMITTED_LIGHT = (("nominal", 0.7), ("dim", 0.15), ("glare", 0.10), ("low_contrast", 0.05))
HARSH_LIGHT = (("nominal", 0.4), ("dim", 0.3), ("glare", 0.2), ("low_contrast", 0.1))

# name -> (factor, value label, overrides, switched_off)
LEVELS = {"nominal": ("nominal", "submitted", {}, False)}
for v in (0.0, 0.05, 0.10):
    LEVELS[f"pose_{v:g}"] = ("pose_sigma_m", v, dict(position_error_sigma_m=v), v == 0)
for v in (0.0, 5.0, 10.0):
    LEVELS[f"yaw_{v:g}"] = ("yaw_sigma_deg", v, dict(yaw_error_sigma_deg=v), v == 0)
for v in (0.0, 0.10, 0.20):
    LEVELS[f"occ_{v:g}"] = ("occlusion_prob", v, dict(occlusion_probability=v), v == 0)
for v in (0.0, 0.10, 0.20):
    LEVELS[f"zone_{v:g}"] = ("zone_occlusion_prob", v, dict(occlusion_zone_probability=v), v == 0)
for v in (0.0, 0.05, 0.10):
    LEVELS[f"fail_{v:g}"] = ("failure_prob", v, dict(failure_probability=v), v == 0)
LEVELS["light_none"] = ("lighting", "none", dict(lighting_conditions=NONE_LIGHT), True)
LEVELS["light_harsh"] = ("lighting", "harsh", dict(lighting_conditions=HARSH_LIGHT), False)
LEVELS["combined_low"] = ("combined", "low", dict(
    position_error_sigma_m=0.01, yaw_error_sigma_deg=1.0, occlusion_probability=0.025,
    occlusion_zone_probability=0.025, failure_probability=0.01,
    lighting_conditions=SUBMITTED_LIGHT), False)
LEVELS["combined_high"] = ("combined", "high", dict(
    position_error_sigma_m=0.05, yaw_error_sigma_deg=5.0, occlusion_probability=0.125,
    occlusion_zone_probability=0.125, failure_probability=0.05,
    lighting_conditions=HARSH_LIGHT), False)

# Supplementary (not preregistered in section 6; logged in section 9): the
# submitted "<source>_only" ablation, re-run held-out to re-test the claim
# "occlusion dominates the fragility" (risk register D2).
_OFF = dict(position_error_sigma_m=0.0, yaw_error_sigma_deg=0.0, occlusion_probability=0.0,
            occlusion_zone_probability=0.0, lighting_conditions=NONE_LIGHT,
            failure_probability=0.0)
def _only(**keep):
    d = dict(_OFF)
    d.update(keep)
    return d
LEVELS["only_none"] = ("only", "none", _only(), True)
LEVELS["only_pose"] = ("only", "pose", _only(position_error_sigma_m=0.02, yaw_error_sigma_deg=2.0), True)
LEVELS["only_occlusion"] = ("only", "occlusion", _only(occlusion_probability=0.05, occlusion_zone_probability=0.05), True)
LEVELS["only_lighting"] = ("only", "lighting", _only(lighting_conditions=SUBMITTED_LIGHT), True)
LEVELS["only_failure"] = ("only", "failure", _only(failure_probability=0.02), True)

# Nominal-valued aliases, for per-factor curves.
NOMINAL_ALIASES = {"pose_sigma_m": 0.02, "yaw_sigma_deg": 2.0, "occlusion_prob": 0.05,
                   "zone_occlusion_prob": 0.05, "failure_prob": 0.02, "lighting": "submitted"}

CORRECTED_LEVELS = list(LEVELS)
AS_SUBMITTED_LEVELS = ["nominal", "pose_0", "pose_0.05", "pose_0.1", "yaw_0", "yaw_5", "yaw_10",
                       "only_none", "only_pose", "only_occlusion", "only_lighting", "only_failure"]
