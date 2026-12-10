"""(a) Every distributed data file matches data/SHA256SUMS; the primary CS-v3 matrix has
the sha256 quoted in the paper's reproducibility statement."""
import hashlib
import os

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data")
CS_V3_SHA256 = "5af86ca415e31207dcbc1c9c09f889e77f1bec7168dcdde7204859fff60ba7e8"


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _manifest():
    with open(os.path.join(DATA, "SHA256SUMS")) as f:
        return [tuple(line.split(None, 1)) for line in f if line.strip()]


@pytest.mark.parametrize("digest,name", _manifest())
def test_manifest_entry(digest, name):
    assert _sha(os.path.join(DATA, name.strip())) == digest


def test_manifest_is_complete():
    listed = {n.strip() for _, n in _manifest()}
    on_disk = {os.path.relpath(os.path.join(dp, f), DATA)
               for dp, _, fs in os.walk(DATA) for f in fs if f != "SHA256SUMS"}
    assert listed == on_disk


def test_primary_candidate_set_hash():
    assert _sha(os.path.join(DATA, "cs_v3", "visibility_export_cs_v3.npz")) == CS_V3_SHA256
