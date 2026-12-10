"""Repository-relative locations of data, results and outputs.

Every path can be overridden with an environment variable, so the code never
depends on where the repository is checked out.

    IOTPLACE_DATA     input data (default: <repo>/data)
    IOTPLACE_RESULTS  shipped processed results (default: <repo>/results)
    IOTPLACE_OUT      where re-run analyses write tables/figures (default: <repo>/reproduced)
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("IOTPLACE_DATA", REPO / "data"))
RESULTS = Path(os.environ.get("IOTPLACE_RESULTS", REPO / "results"))
OUT = Path(os.environ.get("IOTPLACE_OUT", REPO / "reproduced"))

# Candidate sets (visibility exports)
CS_V1 = DATA / "cs_v1" / "visibility_export.npz"                  # submitted candidate set
CS_V3_DIR = DATA / "cs_v3"
CS_V3 = CS_V3_DIR / "visibility_export_cs_v3.npz"                 # primary candidate set
CS_V3_STRICT = CS_V3_DIR / "visibility_export_cs_v3_strict.npz"   # sensitivity variant
CS_V3_SAMEPART = CS_V3_DIR / "visibility_export_cs_v3_samepart.npz"  # sensitivity variant
CS_V3_COUNTS = CS_V3_DIR / "cs_v3_s0.03_counts.npz"               # ray origins sidecar (used by build_vpx)

# Gauge geometry
GEOMETRY_DIR = DATA / "geometry"
GEO_YAW = GEOMETRY_DIR / "gauge_geometry_with_yaw.npz"
GEO_NORMALS = GEOMETRY_DIR / "gauge_geometry_with_normals.npz"

# Resolution-aware matrices and bench envelope
VPX_DIR = DATA / "vpx"
ENVELOPE_5PCT = DATA / "envelope" / "envelope_5pct.json"
