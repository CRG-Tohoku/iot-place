"""Locations used by the Isaac Sim export scripts (all overridable by environment variables).

    GAUGERTF_USD          path to the facility scene USD (NOT distributed; see README.md)
    IOTPLACE_ISAAC_WORK   working directory for intermediate and output files
                          (poses, ray counts, exports); default <repo>/isaac/work
    IOTPLACE_ISAAC_CACHE  working directory of the submitted (CS-v1) pipeline; default <work>/iot_cache
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
USD = os.environ.get("GAUGERTF_USD", os.path.join(REPO, "isaac", "scene", "GaugeRTF.usd"))
WORK = os.environ.get("IOTPLACE_ISAAC_WORK", os.path.join(HERE, "work"))
CACHE = os.environ.get("IOTPLACE_ISAAC_CACHE", os.path.join(WORK, "iot_cache"))
CS_V1 = os.path.join(REPO, "data", "cs_v1", "visibility_export.npz")   # shipped submitted export


def work(*parts):
    return os.path.join(WORK, *parts)
