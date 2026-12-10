"""Calibrate camera-placement readability against gauge-reading outcomes.

The existing :mod:`readability` module scores a ``(pose, gauge)`` pair with a
hand-tuned product of geometric terms::

    R = fov_visible * ray_visible * size_quality * angle_quality

Nothing has ever verified that a pair scoring ``R = 0.8`` actually lets a reader
recover the dial value.  **This module does not assume geometric visibility
equals readability.**  It treats that as the hypothesis to be measured, and
fits a model of the quantity that actually matters::

    P(correct gauge reading | projected size, view angle, occlusion,
                              visible fraction, distance,
                              illumination, contrast, blur)

against observed reading outcomes recorded by
``gauge_exp_9_calibration_render.py``.

Four different notions of "readable" appear in this pipeline and are *never*
conflated:

1. **geometric visibility** -- ``readability.py``, geometry + PhysX occlusion;
2. **proxy-reader success** -- :class:`ProxyNeedleAngleReader` on a rendered
   crop.  A crude image-based needle estimator, **not** an OCR or analog-gauge
   reading model, and never to be described as "actual gauge-reading
   performance";
3. **rendered real-reader success** -- a user-supplied reader (see
   :func:`load_reader_from_spec`) on the same synthetic crops;
4. **real-world camera validation** -- out of scope here.

Every artifact this module writes carries ``label_source``/``reader_backend`` so
a downstream consumer can always tell which of the four it is looking at.

Dependencies: ``numpy`` and the standard library only.  No ``pxr``, no
``isaacsim``, no ``scikit-learn``, no ``scipy``, and OpenCV only as an optional
fast path with an exactly-equivalent NumPy fallback -- so this module and its
tests run on a plain CPU interpreter.
"""

import csv
import hashlib
import importlib
import json
import math
import os
import warnings
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Mapping, Optional, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Gauge value <-> needle degree mapping
#
# Mirrors ``gauge_node.MyGauge`` (min_degree=4, max_degree=268, 0..1 MPa), which
# is what the USD stage's ``mesh_Pointer`` ``xformOp:rotateXYZ`` z-component
# encodes.  Duplicated here rather than imported because ``gauge_node`` imports
# ``omni``/``omni.graph.core`` at module scope and cannot load outside Kit.
# ---------------------------------------------------------------------------

GAUGE_MIN_DEGREE = 4.0
GAUGE_MAX_DEGREE = 268.0
GAUGE_MIN_VALUE = 0.0
GAUGE_MAX_VALUE = 1.0

#: Names reserved for backends that are *not* real gauge readers.
PROXY_BACKEND_NAMES = ("proxy_needle_angle", "proxy_image_quality")


def value_to_needle_deg(value, min_value=GAUGE_MIN_VALUE, max_value=GAUGE_MAX_VALUE,
                        min_degree=GAUGE_MIN_DEGREE, max_degree=GAUGE_MAX_DEGREE):
    """Gauge value (MPa) -> needle rotation in degrees.

    Same formula as ``gauge_node.MyGauge.gasToDegree``.
    """
    span = max_value - min_value
    if span == 0:
        raise ValueError("gauge value range is degenerate (max_value == min_value)")
    frac = (np.asarray(value, dtype=np.float64) - min_value) / span
    return frac * (max_degree - min_degree) + min_degree


def needle_deg_to_value(degree, min_value=GAUGE_MIN_VALUE, max_value=GAUGE_MAX_VALUE,
                        min_degree=GAUGE_MIN_DEGREE, max_degree=GAUGE_MAX_DEGREE):
    """Needle rotation in degrees -> gauge value (MPa).  Inverse of the above."""
    span = max_degree - min_degree
    if span == 0:
        raise ValueError("gauge degree range is degenerate (max_degree == min_degree)")
    frac = (np.asarray(degree, dtype=np.float64) - min_degree) / span
    return frac * (max_value - min_value) + min_value


# ---------------------------------------------------------------------------
# Per-observation data contract
# ---------------------------------------------------------------------------

@dataclass
class GaugeObservation:
    """One rendered ``(camera pose, gauge)`` observation and its reading outcome.

    Flat, CSV-serializable scalars only -- no opaque Python objects are ever
    written to disk.  ``NaN``/``None`` means "missing" and is always paired with
    an explicit ``missing_*`` flag, so a consumer never has to infer whether a
    zero is a measurement or a placeholder.

    Units are documented in the design doc's schema table; briefly:
    ``*_deg`` degrees, ``distance_m`` scene units, ``projected_diameter_px``
    pixels, ``mean_luminance``/``rms_contrast``/``gauge_pixel_occupancy`` in
    ``[0, 1]``, ``laplacian_variance`` in (luma units)^2, gauge values in MPa.
    """

    # provenance
    run_id: str = ""
    scene_id: str = ""
    scene_usd_path: str = ""
    scene_hash: str = ""
    lighting_condition: str = ""
    perturbation: str = "none"

    # identity
    pose_id: int = -1
    gauge_id: int = -1
    gauge_path: str = ""

    # camera pose
    camera_x: float = float("nan")
    camera_y: float = float("nan")
    camera_z: float = float("nan")
    camera_yaw_deg: float = float("nan")

    # geometric signals
    fov_visible: bool = False
    ray_visible: bool = False
    visible_fraction: float = float("nan")
    projected_diameter_px: float = float("nan")
    view_angle_deg: float = float("nan")
    distance_m: float = float("nan")

    # image-quality signals (NaN when no crop is available)
    mean_luminance: float = float("nan")
    rms_contrast: float = float("nan")
    laplacian_variance: float = float("nan")
    gauge_pixel_occupancy: float = float("nan")

    # imagery
    frame_path: str = ""
    crop_path: str = ""

    # reader output
    reader_backend: str = ""
    reader_prediction: float = float("nan")
    reader_prediction_label: str = ""
    reader_confidence: float = float("nan")
    reader_valid: bool = False

    # ground truth + label
    gt_value_mpa: float = float("nan")
    gt_needle_deg: float = float("nan")
    gt_label: str = ""
    reading_tolerance_mpa: float = float("nan")
    correct_reading: bool = False
    label_reason: str = ""

    # explicit missingness
    missing_image: bool = False
    missing_visible_fraction: bool = False
    missing_reader_output: bool = False


OBSERVATION_FIELDS = tuple(f.name for f in fields(GaugeObservation))

_BOOL_FIELDS = frozenset(
    f.name for f in fields(GaugeObservation) if f.type is bool or f.type == "bool"
)
_INT_FIELDS = frozenset(
    f.name for f in fields(GaugeObservation) if f.type is int or f.type == "int"
)
_FLOAT_FIELDS = frozenset(
    f.name for f in fields(GaugeObservation) if f.type is float or f.type == "float"
)


def _fmt_csv(name, value):
    if name in _BOOL_FIELDS:
        return "True" if value else "False"
    if name in _FLOAT_FIELDS:
        if value is None:
            return ""
        v = float(value)
        # NaN is written as an empty cell so "missing" is visible in a
        # spreadsheet; the paired missing_* flag carries the same fact.
        return "" if math.isnan(v) else repr(v)
    if value is None:
        return ""
    return str(value)


def _parse_csv(name, text):
    if name in _BOOL_FIELDS:
        return text.strip().lower() in ("true", "1", "yes")
    if name in _INT_FIELDS:
        return int(text) if text.strip() else -1
    if name in _FLOAT_FIELDS:
        return float(text) if text.strip() else float("nan")
    return text


def save_observations_csv(observations: Sequence[GaugeObservation], path):
    """Write ``observations.csv``.  Column order is :data:`OBSERVATION_FIELDS`."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(OBSERVATION_FIELDS)
        for obs in observations:
            row = asdict(obs)
            writer.writerow([_fmt_csv(name, row[name]) for name in OBSERVATION_FIELDS])
    return path


def load_observations_csv(path):
    """Read ``observations.csv`` back into :class:`GaugeObservation` records.

    Unknown columns are ignored and absent columns keep their dataclass default,
    so a dataset written by an older revision still loads.
    """
    out = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            kwargs = {}
            for name in OBSERVATION_FIELDS:
                if name in row and row[name] is not None:
                    kwargs[name] = _parse_csv(name, row[name])
            out.append(GaugeObservation(**kwargs))
    return out


def observations_to_columns(observations: Sequence[GaugeObservation]):
    """``{field_name: np.ndarray}`` view of a list of observations.

    Bool fields become float 0/1, so they can feed the design matrix directly.
    """
    columns = {}
    for name in OBSERVATION_FIELDS:
        values = [getattr(o, name) for o in observations]
        if name in _BOOL_FIELDS:
            columns[name] = np.asarray(values, dtype=np.float64)
        elif name in _FLOAT_FIELDS:
            columns[name] = np.asarray(values, dtype=np.float64)
        elif name in _INT_FIELDS:
            columns[name] = np.asarray(values, dtype=np.int64)
        else:
            columns[name] = np.asarray(values, dtype=object)
    return columns


@dataclass
class DatasetMetadata:
    """Everything needed to reproduce a calibration dataset.

    Written next to ``observations.csv`` as ``dataset_metadata.json``.
    """

    run_id: str = ""
    scene_id: str = ""
    scene_usd_path: str = ""
    scene_hash: str = ""
    seed: int = 0
    renderer: str = ""
    headless: bool = True
    image_width: int = 0
    image_height: int = 0
    fov_y_deg: float = float("nan")
    aspect: float = float("nan")
    near: float = float("nan")
    far: float = float("nan")
    focal_length_mm: float = float("nan")
    horizontal_aperture_mm: float = float("nan")
    vertical_aperture_mm: float = float("nan")
    crop_size_px: int = 0
    crop_window_scale: float = float("nan")
    #: RTX accumulation subframes per render; 1 is noisy enough to swamp a needle.
    rt_subframes: int = 1
    #: In-memory USD asset-path repair applied before rendering (rules, counts,
    #: and anything still unresolved). Blank dial textures would otherwise make
    #: a "can it be read" question meaningless.
    asset_remap: dict = field(default_factory=dict)
    lighting_conditions: dict = field(default_factory=dict)
    perturbations: dict = field(default_factory=dict)
    sampling: dict = field(default_factory=dict)
    reader_backend: str = ""
    reader_config: dict = field(default_factory=dict)
    label_source: str = ""
    reading_tolerance_mpa: float = float("nan")
    gauge_value_range_mpa: tuple = (GAUGE_MIN_VALUE, GAUGE_MAX_VALUE)
    gauge_degree_range: tuple = (GAUGE_MIN_DEGREE, GAUGE_MAX_DEGREE)
    needle_mapping: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)
    notes: str = ""


def save_dataset_metadata(meta: DatasetMetadata, path):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "w") as f:
        json.dump(asdict(meta), f, indent=2, default=_json_default)
    return path


def load_dataset_metadata(path):
    with open(path) as f:
        payload = json.load(f)
    known = {f.name for f in fields(DatasetMetadata)}
    return DatasetMetadata(**{k: v for k, v in payload.items() if k in known})


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return str(obj)


def file_hash(path, n_chars=16):
    """First ``n_chars`` of a file's sha256, for recording scene provenance."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n_chars]


# ---------------------------------------------------------------------------
# Image-quality features
#
# All metrics are deterministic and robust to empty / grayscale / RGB / RGBA
# input.  A missing or empty image yields NaN for every metric (never 0) plus
# ``missing_image=True``.
# ---------------------------------------------------------------------------

#: BT.601 luma weights.
_LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float64)

#: Background luma an RGBA image is composited over.  Mid-grey rather than
#: black, so a fully transparent crop does not masquerade as a very dark one.
RGBA_BACKGROUND_LUMA = 0.5


def to_luma(image):
    """``(H, W)`` float64 luma in ``[0, 1]``, or ``None`` for a missing/empty image.

    Accepts ``None``, an empty array, ``(H, W)`` grayscale, ``(H, W, 1)``,
    ``(H, W, 3)`` RGB, or ``(H, W, 4)`` RGBA.  Integer input is scaled by
    ``1/255``; floating input is assumed already normalized and is clipped to
    ``[0, 1]``.  RGBA is alpha-composited over :data:`RGBA_BACKGROUND_LUMA`.
    """
    if image is None:
        return None
    arr = np.asarray(image)
    if arr.size == 0:
        return None
    if arr.ndim == 1:
        return None

    if np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.float64) / 255.0
    elif np.issubdtype(arr.dtype, np.bool_):
        arr = arr.astype(np.float64)
    else:
        arr = arr.astype(np.float64)

    if arr.ndim == 2:
        luma = arr
    elif arr.ndim == 3 and arr.shape[2] == 1:
        luma = arr[:, :, 0]
    elif arr.ndim == 3 and arr.shape[2] == 3:
        luma = arr @ _LUMA_WEIGHTS
    elif arr.ndim == 3 and arr.shape[2] == 4:
        rgb = arr[:, :, :3] @ _LUMA_WEIGHTS
        alpha = np.clip(arr[:, :, 3], 0.0, 1.0)
        luma = alpha * rgb + (1.0 - alpha) * RGBA_BACKGROUND_LUMA
    else:
        raise ValueError(f"unsupported image shape {arr.shape} for luma conversion")

    return np.clip(luma, 0.0, 1.0)


def mean_luminance(image):
    """Mean BT.601 luma over the image, in ``[0, 1]``.  NaN if unavailable."""
    luma = to_luma(image)
    if luma is None:
        return float("nan")
    return float(luma.mean())


def rms_contrast(image):
    """Population standard deviation of luma, in ``[0, 0.5]``.  NaN if unavailable."""
    luma = to_luma(image)
    if luma is None:
        return float("nan")
    return float(luma.std())


def _laplacian_numpy(luma):
    """4-neighbour Laplacian with replicated borders -- matches ``cv2.Laplacian``
    with ``ksize=1`` and ``BORDER_REPLICATE``."""
    padded = np.pad(luma, 1, mode="edge")
    return (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - 4.0 * luma
    )


def laplacian_variance(image, use_opencv=True):
    """Variance of the 4-neighbour Laplacian -- higher means sharper.

    Units are (luma units)^2 and unbounded above, so callers feeding this to a
    linear model should use ``log1p``.  Uses ``cv2.Laplacian`` when OpenCV is
    importable and an equivalent NumPy convolution otherwise; the two paths are
    tested to agree.  NaN when the image is missing or smaller than 3x3.
    """
    luma = to_luma(image)
    if luma is None or luma.shape[0] < 3 or luma.shape[1] < 3:
        return float("nan")

    if use_opencv:
        try:
            import cv2  # noqa: PLC0415 -- optional fast path, must stay lazy
        except ImportError:
            pass
        else:
            lap = cv2.Laplacian(luma, cv2.CV_64F, ksize=1,
                                borderType=cv2.BORDER_REPLICATE)
            return float(np.var(lap))

    return float(np.var(_laplacian_numpy(luma)))


def gauge_pixel_occupancy(semantic_crop, gauge_ids):
    """Fraction of crop pixels carrying one of ``gauge_ids``, in ``[0, 1]``.

    ``semantic_crop`` is a ``(H, W)`` integer semantic-id image cropped to the
    same window as the RGB crop.  NaN when no semantic data is supplied -- the
    signal is genuinely unknown, not zero.
    """
    if semantic_crop is None:
        return float("nan")
    arr = np.asarray(semantic_crop)
    if arr.size == 0:
        return float("nan")
    wanted = np.asarray(list(gauge_ids) if not np.isscalar(gauge_ids) else [gauge_ids])
    if wanted.size == 0:
        return float("nan")
    return float(np.isin(arr, wanted).mean())


def image_quality_features(rgb_crop, semantic_crop=None, gauge_ids=()):
    """All four image metrics plus the ``missing_image`` flag, as a dict."""
    luma = to_luma(rgb_crop)
    missing = luma is None
    return {
        "mean_luminance": float("nan") if missing else float(luma.mean()),
        "rms_contrast": float("nan") if missing else float(luma.std()),
        "laplacian_variance": laplacian_variance(rgb_crop),
        "gauge_pixel_occupancy": gauge_pixel_occupancy(semantic_crop, gauge_ids),
        "missing_image": bool(missing),
    }


# ---------------------------------------------------------------------------
# Gauge-reader interface
# ---------------------------------------------------------------------------

@dataclass
class GaugeReadingPrediction:
    """What a gauge-reading backend returns for one crop.

    ``valid_prediction=False`` means the backend could not read the gauge at
    all.  That is a legitimate, informative outcome -- it is labelled incorrect
    and kept in the dataset, never silently dropped.
    """

    predicted_value: Optional[float] = None
    predicted_label: Optional[str] = None
    confidence: Optional[float] = None
    valid_prediction: bool = False
    diagnostics: dict = field(default_factory=dict)


try:  # Protocol needs typing_extensions on very old interpreters; degrade cleanly.
    from typing import Protocol, runtime_checkable

    @runtime_checkable
    class GaugeReader(Protocol):
        """Structural interface every reading backend satisfies."""

        backend_name: str

        def predict(self, image: np.ndarray,
                    metadata: Mapping[str, Any]) -> GaugeReadingPrediction:
            ...
except ImportError:  # pragma: no cover -- python < 3.8
    class GaugeReader:  # type: ignore[no-redef]
        backend_name = ""

        def predict(self, image, metadata):
            raise NotImplementedError


def estimate_needle_bearing_deg(image, dial_radius_frac=0.9, n_bearings=360,
                                n_samples=32, gap_tolerance=1,
                                inner_frac=0.12, outer_frac=0.88):
    """Bearing of the longest hub-anchored dark radial run, in ``[0, 360)``.

    Taking simply the *darkest* radial spoke does not work on a real dial: the
    tick marks and printed numerals are just as dark as the needle, so the
    darkest bearing lands on a tick cluster about as often as on the pointer.
    (Measured on rendered crops from this scene, that heuristic left a ~60 deg
    mean residual against the commanded needle angle -- i.e. noise.)

    What distinguishes the needle is *shape*, not darkness: it is a contiguous
    dark run starting at the hub and extending outward.  Ticks are detached
    from the hub at the rim, and numerals are short blobs at mid radius.  So
    each bearing is scored by the length of the dark run **anchored at the
    innermost sample**, tolerating ``gap_tolerance`` bright samples for
    anti-aliasing.

    ``dial_radius_frac`` is the dial's radius as a fraction of the crop
    half-size; a caller that crops a window ``k`` times the projected dial
    diameter should pass ``1 / k``.  Radii are sampled between ``inner_frac``
    and ``outer_frac`` of that dial radius, staying inside the tick ring.

    0 deg points right (+x), increasing counter-clockwise (image -y is up).

    Returns ``(bearing_deg, score)``.  ``score`` in ``[0, 1]`` combines how far
    the run reaches with how dark it is; blur, darkness and low contrast all
    drive it toward 0.  Returns ``(nan, nan)`` for a missing or too-small crop.
    """
    luma = to_luma(image)
    if luma is None or min(luma.shape[:2]) < 8:
        return float("nan"), float("nan")

    h, w = luma.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    dial_r = max(min(h, w) / 2.0 * float(dial_radius_frac), 2.0)
    radii = np.linspace(inner_frac * dial_r, outer_frac * dial_r, n_samples)
    bearings = np.arange(n_bearings, dtype=np.float64) * (360.0 / n_bearings)
    theta = np.radians(bearings)

    # Nearest-neighbour sampling keeps this dependency-free and exactly
    # reproducible at the 1-degree resolution used here.
    xs = np.clip(np.rint(cx + np.outer(np.cos(theta), radii)).astype(int), 0, w - 1)
    ys = np.clip(np.rint(cy - np.outer(np.sin(theta), radii)).astype(int), 0, h - 1)
    samples = luma[ys, xs]                       # (n_bearings, n_samples)

    # Split dark from light using the dial's own luminance spread, so the
    # threshold adapts to bright and dim renders alike.
    #
    # The floor is the darkest sample, not a low percentile: a needle covers
    # only a few of 360 bearings, so even the 5th percentile is still dial face
    # and the spread would collapse to zero on a perfectly clean render.  The
    # ceiling is the median, which is reliably dial face.  A flat crop makes the
    # two coincide and yields no dark samples, which is the intended "nothing to
    # read here" answer.
    flat = samples.reshape(-1)
    lo, mid = float(flat.min()), float(np.median(flat))
    spread = mid - lo
    if spread <= 1e-6:
        return float("nan"), 0.0
    threshold = lo + 0.45 * spread
    dark = samples < threshold

    # Run length anchored at the hub, allowing a small gap for anti-aliasing.
    n_b, n_s = dark.shape
    run = np.zeros(n_b, dtype=np.float64)
    budget = np.full(n_b, float(gap_tolerance))
    alive = np.ones(n_b, dtype=bool)
    for k in range(n_s):
        col = dark[:, k]
        # A dark sample extends the run; a bright one spends gap budget, and a
        # bearing whose budget runs out stops accumulating for good.
        run += alive & col
        spent = alive & ~col
        budget = np.where(spent, budget - 1.0, budget)
        alive = alive & ~(spent & (budget < 0))

    best = int(np.argmax(run))
    if run[best] <= 0:
        return float("nan"), 0.0

    # Sub-degree refinement: circular mean over every bearing within one sample
    # of the best run, so a needle a few pixels wide does not quantise to
    # whichever single bearing happened to win.
    near = run >= run[best] - 1.0
    ang = np.radians(bearings[near])
    weights = run[near]
    bearing = math.degrees(math.atan2(
        float((np.sin(ang) * weights).sum()), float((np.cos(ang) * weights).sum()))) % 360.0

    run_frac = float(run[best]) / n_s
    # Absolute darkness contrast, so a washed-out dial scores low even when the
    # run is long -- ``spread`` is relative and would normalise that away.
    darkness = float(np.clip((mid - samples[best].min()) / 0.5, 0.0, 1.0))
    return float(bearing), float(np.clip(run_frac * darkness, 0.0, 1.0))


def fit_needle_mapping(bearings_deg, gt_degrees):
    """Fit ``needle_deg ~= sign * bearing + offset`` (mod 360) from examples.

    The image-space bearing a needle appears at is related to the USD
    ``xformOp:rotateXYZ`` z-component by a fixed rotation and a possible mirror,
    both of which depend on how the gauge asset is authored and on the camera's
    handedness.  Rather than guess that convention, it is *measured* from a
    high-quality subset of rendered observations.

    Returns ``{"sign": +1|-1, "offset_deg": float, "residual_deg": float,
    "n": int}``.  ``residual_deg`` is the mean absolute circular residual and is
    the honest indicator of whether the proxy reader can work at all on this
    asset -- a large residual means the scan is not finding the needle.
    """
    bearings = np.asarray(bearings_deg, dtype=np.float64)
    truth = np.asarray(gt_degrees, dtype=np.float64)
    good = np.isfinite(bearings) & np.isfinite(truth)
    bearings, truth = bearings[good], truth[good]
    if bearings.size == 0:
        return {"sign": 1, "offset_deg": 0.0, "residual_deg": float("nan"), "n": 0}

    best = None
    for sign in (1.0, -1.0):
        delta = np.radians(truth - sign * bearings)
        # Circular mean of the offset, so wrap-around near 0/360 is handled.
        offset = math.degrees(math.atan2(np.sin(delta).mean(), np.cos(delta).mean()))
        residual = _circular_abs_diff(truth, sign * bearings + offset)
        score = float(residual.mean())
        if best is None or score < best[0]:
            best = (score, sign, offset % 360.0)

    residual, sign, offset = best
    return {"sign": int(sign), "offset_deg": float(offset),
            "residual_deg": float(residual), "n": int(bearings.size)}


def _circular_abs_diff(a, b):
    """Absolute difference between angles in degrees, wrapped to ``[0, 180]``."""
    d = (np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) % 360.0
    return np.minimum(d, 360.0 - d)


def apply_needle_mapping(bearing_deg, mapping):
    """Image bearing -> needle degree using a :func:`fit_needle_mapping` result."""
    sign = float(mapping.get("sign", 1))
    offset = float(mapping.get("offset_deg", 0.0))
    return (sign * np.asarray(bearing_deg, dtype=np.float64) + offset) % 360.0


class ProxyNeedleAngleReader:
    """A crude, deterministic, image-based needle estimator.

    **This is a proxy, not an OCR or analog-gauge-reading model.**  Its output
    must never be described as actual gauge-reading performance; it exists so the
    calibration pipeline is runnable and testable without a GPU or a proprietary
    reader.  Swap in a real backend via :func:`load_reader_from_spec`.

    It is image-based on purpose.  A proxy that thresholded the geometric
    features would make the calibration circular -- the model would be fitted to
    rediscover the very thresholds that generated its own labels.  This one
    looks at pixels: :func:`estimate_needle_bearing_deg` finds the darkest radial
    spoke, a measured mapping (see :func:`fit_needle_mapping`) converts that
    bearing to a needle degree, and :func:`needle_deg_to_value` converts it to
    MPa.

    ``min_score`` is the needle-detection score below which the reader declares
    it cannot read the dial (``valid_prediction=False``).  ``dial_radius_frac``
    is the dial radius as a fraction of the crop half-size -- a caller cropping
    a window ``k`` times the projected dial diameter should pass ``1 / k``.
    """

    backend_name = "proxy_needle_angle"

    def __init__(self, mapping=None, min_score=0.15, min_crop_px=12,
                 dial_radius_frac=0.9,
                 min_value=GAUGE_MIN_VALUE, max_value=GAUGE_MAX_VALUE,
                 min_degree=GAUGE_MIN_DEGREE, max_degree=GAUGE_MAX_DEGREE):
        self.mapping = dict(mapping) if mapping else {"sign": 1, "offset_deg": 0.0}
        self.min_score = float(min_score)
        self.min_crop_px = int(min_crop_px)
        self.dial_radius_frac = float(dial_radius_frac)
        self.min_value = float(min_value)
        self.max_value = float(max_value)
        self.min_degree = float(min_degree)
        self.max_degree = float(max_degree)

    def config(self):
        return {
            "backend_name": self.backend_name,
            "is_proxy": True,
            "detector": "longest hub-anchored dark radial run",
            "mapping": dict(self.mapping),
            "min_score": self.min_score,
            "min_crop_px": self.min_crop_px,
            "dial_radius_frac": self.dial_radius_frac,
        }

    def bearing(self, image):
        """Raw ``(bearing_deg, score)`` -- used to fit the needle mapping."""
        return estimate_needle_bearing_deg(image, dial_radius_frac=self.dial_radius_frac)

    def predict(self, image, metadata=None):
        luma = to_luma(image)
        if luma is None:
            return GaugeReadingPrediction(
                valid_prediction=False,
                diagnostics={"reason": "missing_image", "backend": self.backend_name},
            )
        if min(luma.shape[:2]) < self.min_crop_px:
            return GaugeReadingPrediction(
                valid_prediction=False,
                diagnostics={"reason": "crop_too_small", "backend": self.backend_name,
                             "crop_px": int(min(luma.shape[:2]))},
            )

        # The caller knows the achieved crop window, which can differ from the
        # requested one when the window had to shrink to stay in frame; trust
        # its per-crop value over the constructor default.
        frac = (metadata or {}).get("dial_radius_frac") or self.dial_radius_frac
        bearing, score = estimate_needle_bearing_deg(image, dial_radius_frac=frac)
        if not math.isfinite(bearing) or score < self.min_score:
            return GaugeReadingPrediction(
                valid_prediction=False,
                confidence=0.0 if math.isfinite(score) else None,
                diagnostics={"reason": "no_needle_detected",
                             "backend": self.backend_name,
                             "needle_score": None if not math.isfinite(score) else score},
            )

        needle_deg = float(apply_needle_mapping(bearing, self.mapping))
        # Tip/tail disambiguation. A needle has a counterweight opposite the
        # pointer, so the detector sometimes locks onto the tail and reports a
        # bearing 180 deg out. The dial's scale spans min_degree..max_degree
        # (4..268), leaving a ~96 deg dead zone the needle can never occupy: a
        # reading that lands there is therefore the tail, and the opposite
        # direction is the pointer. This resolves the subset of flips that fall
        # in the dead zone; a flip landing inside the arc is not detectable this
        # way and remains a genuine reading error.
        flipped = False
        if not (self.min_degree <= needle_deg <= self.max_degree):
            alternative = (needle_deg + 180.0) % 360.0
            if self.min_degree <= alternative <= self.max_degree:
                needle_deg, flipped = alternative, True
            else:
                dead_mid = (self.max_degree + self.min_degree + 360.0) / 2.0
                needle_deg = self.min_degree if needle_deg > dead_mid else self.max_degree
        needle_deg = float(np.clip(needle_deg, self.min_degree, self.max_degree))

        value = float(needle_deg_to_value(
            needle_deg, self.min_value, self.max_value, self.min_degree, self.max_degree))
        # Confidence is the detection score rescaled above the accept threshold.
        # It is a monotone readability cue, not a probability of correctness.
        confidence = float(np.clip(
            (score - self.min_score) / max(1.0 - self.min_score, 1e-9), 0.0, 1.0))
        return GaugeReadingPrediction(
            predicted_value=value,
            confidence=confidence,
            valid_prediction=True,
            diagnostics={"backend": self.backend_name, "bearing_deg": bearing,
                         "needle_score": score, "needle_deg": needle_deg,
                         "dial_radius_frac": frac, "tail_flip": flipped},
        )


class ImageQualityProxyReader:
    """Threshold-on-image-quality proxy -- kept for fast tests and as a warning.

    **Circularity demonstration.**  Its verdict is a deterministic function of
    brightness, contrast and sharpness, which are also calibration features, so a
    model fitted on its labels scores implausibly well while learning nothing
    about reading gauges.  It is never the dataset default; use
    :class:`ProxyNeedleAngleReader` or a real backend instead.
    """

    backend_name = "proxy_image_quality"

    def __init__(self, min_luminance=0.08, max_luminance=0.97,
                 min_contrast=0.04, min_sharpness=1e-4, min_crop_px=12):
        self.min_luminance = float(min_luminance)
        self.max_luminance = float(max_luminance)
        self.min_contrast = float(min_contrast)
        self.min_sharpness = float(min_sharpness)
        self.min_crop_px = int(min_crop_px)

    def config(self):
        return {"backend_name": self.backend_name, "is_proxy": True,
                "circularity_warning": "labels are a function of the calibration features",
                "min_luminance": self.min_luminance, "max_luminance": self.max_luminance,
                "min_contrast": self.min_contrast, "min_sharpness": self.min_sharpness}

    def predict(self, image, metadata=None):
        luma = to_luma(image)
        if luma is None or min(luma.shape[:2]) < self.min_crop_px:
            return GaugeReadingPrediction(
                valid_prediction=False,
                diagnostics={"reason": "missing_or_tiny_image", "backend": self.backend_name},
            )
        lum, con = float(luma.mean()), float(luma.std())
        sharp = laplacian_variance(image)
        ok = (self.min_luminance <= lum <= self.max_luminance
              and con >= self.min_contrast
              and math.isfinite(sharp) and sharp >= self.min_sharpness)
        truth = None if metadata is None else metadata.get("gt_value_mpa")
        # When it "reads" successfully it simply echoes the truth: this backend
        # models *whether* a read succeeds, not what the value is.
        return GaugeReadingPrediction(
            predicted_value=float(truth) if (ok and truth is not None) else None,
            confidence=1.0 if ok else 0.0,
            valid_prediction=bool(ok),
            diagnostics={"backend": self.backend_name, "mean_luminance": lum,
                         "rms_contrast": con, "laplacian_variance": sharp},
        )


def load_reader_from_spec(spec, **kwargs):
    """Load a user-supplied reader from ``"package.module:factory"``.

    ``factory`` may be a class or a callable returning an object with a
    ``backend_name`` attribute and a ``predict(image, metadata)`` method.  The
    name must differ from the built-in proxy names so that no artifact can claim
    real-reader provenance for proxy output.
    """
    if ":" not in spec:
        raise ValueError(f"reader spec must be 'module:factory', got {spec!r}")
    module_name, factory_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    try:
        factory = getattr(module, factory_name)
    except AttributeError as exc:
        raise ValueError(f"{module_name} has no attribute {factory_name!r}") from exc

    reader = factory(**kwargs)
    if not hasattr(reader, "predict") or not callable(reader.predict):
        raise TypeError(f"{spec} did not produce an object with a callable predict()")
    name = getattr(reader, "backend_name", "")
    if not name:
        raise TypeError(f"{spec} produced a reader with no backend_name")
    if name in PROXY_BACKEND_NAMES:
        raise ValueError(
            f"{spec} claims backend_name={name!r}, which is reserved for the built-in "
            "proxies; a real reader must use a distinct name so artifacts cannot "
            "misattribute proxy results as real gauge-reading performance"
        )
    return reader


BUILTIN_READERS = {
    "proxy_needle_angle": ProxyNeedleAngleReader,
    "proxy_image_quality": ImageQualityProxyReader,
}


def build_reader(spec, **kwargs):
    """``build_reader("proxy_needle_angle")`` or ``build_reader("pkg.mod:factory")``."""
    if spec in BUILTIN_READERS:
        return BUILTIN_READERS[spec](**kwargs)
    return load_reader_from_spec(spec, **kwargs)


def reading_is_correct(prediction: GaugeReadingPrediction, gt_value=None,
                       tolerance=0.05, gt_label=None, categorical=False):
    """``(correct, reason)`` for one prediction against ground truth.

    An invalid prediction is **incorrect**, not missing: "the reader could not
    read this gauge" is precisely the outcome being modelled.  Absent ground
    truth raises rather than guessing.
    """
    if prediction is None:
        return False, "no_prediction"
    if not prediction.valid_prediction:
        return False, str(prediction.diagnostics.get("reason", "invalid_prediction"))

    if categorical:
        if gt_label is None or gt_label == "":
            raise ValueError("categorical labelling requires a non-empty gt_label")
        if prediction.predicted_label is None:
            return False, "no_predicted_label"
        return (prediction.predicted_label == gt_label,
                "label_match" if prediction.predicted_label == gt_label else "label_mismatch")

    if gt_value is None or (isinstance(gt_value, float) and math.isnan(gt_value)):
        raise ValueError("numeric labelling requires a finite gt_value")
    if prediction.predicted_value is None or not math.isfinite(prediction.predicted_value):
        return False, "no_predicted_value"
    err = abs(float(prediction.predicted_value) - float(gt_value))
    return (err <= tolerance,
            "within_tolerance" if err <= tolerance else "outside_tolerance")


# ---------------------------------------------------------------------------
# Feature schemas
# ---------------------------------------------------------------------------

#: feature name -> (source column, transform)
FEATURE_SOURCES = {
    "projected_diameter_px": ("projected_diameter_px", "identity"),
    "log1p_projected_diameter_px": ("projected_diameter_px", "log1p"),
    "view_angle_deg": ("view_angle_deg", "identity"),
    "cos_view_angle": ("view_angle_deg", "cos_deg"),
    "distance_m": ("distance_m", "identity"),
    "ray_visible": ("ray_visible", "identity"),
    "visible_fraction": ("visible_fraction", "identity"),
    "mean_luminance": ("mean_luminance", "identity"),
    "rms_contrast": ("rms_contrast", "identity"),
    "log1p_laplacian_variance": ("laplacian_variance", "log1p"),
    "gauge_pixel_occupancy": ("gauge_pixel_occupancy", "identity"),
}

MISSING_SUFFIX = "__missing"


@dataclass(frozen=True)
class FeatureSchema:
    """Ordered feature list plus which features may be missing.

    Optional features contribute an extra ``<name>__missing`` indicator column,
    so "unknown" is a state the model can learn from rather than a fabricated
    value silently imputed as if measured.
    """

    name: str
    features: tuple
    optional: tuple = ()

    def columns(self):
        """Full design-matrix column order, indicators included."""
        cols = []
        for feat in self.features:
            cols.append(feat)
            if feat in self.optional:
                cols.append(feat + MISSING_SUFFIX)
        return tuple(cols)

    def to_dict(self):
        return {"name": self.name, "features": list(self.features),
                "optional": list(self.optional)}

    @staticmethod
    def from_dict(payload):
        return FeatureSchema(name=payload["name"],
                             features=tuple(payload["features"]),
                             optional=tuple(payload.get("optional", ())))


#: The only schema computable for every candidate pose without rendering it, so
#: the only one the exported placement matrix can use.
GEOMETRY_ONLY_SCHEMA = FeatureSchema(
    name="geometry_only",
    features=("projected_diameter_px", "log1p_projected_diameter_px",
              "view_angle_deg", "cos_view_angle", "distance_m",
              "ray_visible", "visible_fraction"),
    optional=("visible_fraction",),
)

#: Adds the rendered image-quality signals.  Diagnostic only -- it cannot be
#: evaluated on a pose that was never rendered.
FULL_SCHEMA = FeatureSchema(
    name="full",
    features=GEOMETRY_ONLY_SCHEMA.features + (
        "mean_luminance", "rms_contrast", "log1p_laplacian_variance",
        "gauge_pixel_occupancy"),
    optional=GEOMETRY_ONLY_SCHEMA.optional + (
        "mean_luminance", "rms_contrast", "log1p_laplacian_variance",
        "gauge_pixel_occupancy"),
)

SCHEMAS = {s.name: s for s in (GEOMETRY_ONLY_SCHEMA, FULL_SCHEMA)}


def _transform(values, kind):
    v = np.asarray(values, dtype=np.float64)
    if kind == "identity":
        return v
    if kind == "log1p":
        return np.log1p(np.clip(v, 0.0, None))
    if kind == "cos_deg":
        return np.cos(np.radians(v))
    raise ValueError(f"unknown feature transform {kind!r}")


def build_design_matrix(columns: Mapping[str, Any], schema: FeatureSchema):
    """``(X, column_names)`` with NaNs left in place for the model to impute.

    ``columns`` maps raw column names (the :class:`GaugeObservation` field names)
    to 1-D arrays.  Works equally for a rendered dataset and for the full
    geometric cross-product used by the matrix export -- both just supply columns.
    """
    n = None
    for feat in schema.features:
        source, _ = FEATURE_SOURCES[feat]
        if source not in columns:
            raise KeyError(
                f"schema {schema.name!r} needs column {source!r} for feature {feat!r}; "
                f"available: {sorted(columns)}"
            )
        length = len(np.atleast_1d(columns[source]))
        n = length if n is None else n
        if length != n:
            raise ValueError(f"column {source!r} has length {length}, expected {n}")

    blocks, names = [], []
    for feat in schema.features:
        source, kind = FEATURE_SOURCES[feat]
        values = _transform(np.atleast_1d(columns[source]), kind)
        blocks.append(values)
        names.append(feat)
        if feat in schema.optional:
            blocks.append(np.isnan(values).astype(np.float64))
            names.append(feat + MISSING_SUFFIX)

    return np.column_stack(blocks) if blocks else np.zeros((n or 0, 0)), tuple(names)


# ---------------------------------------------------------------------------
# Grouped splitting
# ---------------------------------------------------------------------------

@dataclass
class GroupSplit:
    """Row indices per split, plus the group ids that produced them."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    group_by: str = ""
    groups_train: tuple = ()
    groups_val: tuple = ()
    groups_test: tuple = ()

    def to_dict(self):
        return {
            "group_by": self.group_by,
            "n_train": int(len(self.train)), "n_val": int(len(self.val)),
            "n_test": int(len(self.test)),
            "groups_train": list(self.groups_train),
            "groups_val": list(self.groups_val),
            "groups_test": list(self.groups_test),
        }


def make_group_keys(columns: Mapping[str, Any], group_by="gauge"):
    """``(n,)`` object array of group keys.

    ``group_by`` is ``"gauge"``, ``"scene"`` or ``"gauge+scene"``.  Grouping by
    gauge is what prevents pose-level leakage: every pose observing a given gauge
    lands in the same split, so a test gauge is never seen during training from
    any pose or any lighting condition.
    """
    def col(name):
        if name not in columns:
            raise KeyError(f"grouping by {group_by!r} needs column {name!r}")
        return [str(v) for v in np.atleast_1d(columns[name])]

    if group_by == "gauge":
        keys = col("gauge_path")
    elif group_by == "scene":
        keys = col("scene_id")
    elif group_by == "gauge+scene":
        keys = [f"{s}|{g}" for s, g in zip(col("scene_id"), col("gauge_path"))]
    else:
        raise ValueError(f"unknown group_by {group_by!r}; "
                         "expected 'gauge', 'scene' or 'gauge+scene'")
    return np.asarray(keys, dtype=object)


def grouped_split(group_keys, fractions=(0.6, 0.2, 0.2), seed=0, group_by=""):
    """Split rows into train/val/test so that no group straddles two splits.

    Groups are shuffled with a seeded RNG and dealt out until each split's row
    quota is met, so the *row* proportions land near ``fractions`` even when
    groups differ wildly in size.  With very few groups (this project has 30
    gauges) a split can end up empty; that is reported by the caller rather than
    papered over.
    """
    keys = np.asarray(group_keys, dtype=object)
    n = len(keys)
    if n == 0:
        empty = np.zeros(0, dtype=np.int64)
        return GroupSplit(empty, empty.copy(), empty.copy(), group_by=group_by)

    f_train, f_val, f_test = (float(x) for x in fractions)
    total = f_train + f_val + f_test
    if total <= 0:
        raise ValueError("split fractions must sum to a positive number")
    f_train, f_val, f_test = f_train / total, f_val / total, f_test / total

    unique = sorted({str(k) for k in keys})
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(unique))
    shuffled = [unique[i] for i in order]

    sizes = {g: int((keys == g).sum()) for g in unique}
    quota = [f_train * n, f_val * n, f_test * n]
    assigned = [0.0, 0.0, 0.0]
    buckets = [[], [], []]

    for g in shuffled:
        # Give the group to whichever split is furthest below its row quota;
        # ties break toward train, then val, then test.
        deficits = [quota[i] - assigned[i] for i in range(3)]
        target = int(np.argmax(deficits))
        buckets[target].append(g)
        assigned[target] += sizes[g]

    def rows(group_list):
        if not group_list:
            return np.zeros(0, dtype=np.int64)
        mask = np.isin(keys.astype(str), np.asarray(group_list, dtype=str))
        return np.flatnonzero(mask).astype(np.int64)

    return GroupSplit(
        train=rows(buckets[0]), val=rows(buckets[1]), test=rows(buckets[2]),
        group_by=group_by,
        groups_train=tuple(sorted(buckets[0])),
        groups_val=tuple(sorted(buckets[1])),
        groups_test=tuple(sorted(buckets[2])),
    )


# ---------------------------------------------------------------------------
# Calibration model -- L2-regularized logistic regression in pure NumPy
# ---------------------------------------------------------------------------

def sigmoid(z):
    """Numerically stable logistic function."""
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos, neg = z >= 0, z < 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[neg])
    out[neg] = ez / (1.0 + ez)
    return out


@dataclass
class LogisticCalibrator:
    """Regularized logistic regression, fitted with Newton/IRLS in NumPy.

    Deliberately transparent and dependency-free: ``scikit-learn`` is not
    installed on the target host, and a linear model in standardized features is
    inspectable coefficient by coefficient.  The ridge term keeps the Hessian
    invertible; if it is still ill-conditioned the fit falls back to gradient
    descent rather than returning a silently broken solution.

    ``predict_proba`` returns ``P(correct reading)`` -- the label source that
    defined "correct" is carried in :attr:`label_source`/:attr:`reader_backend`.
    """

    schema: FeatureSchema = None
    column_names: tuple = ()
    medians: np.ndarray = None
    mean: np.ndarray = None
    std: np.ndarray = None
    coef: np.ndarray = None
    intercept: float = 0.0
    l2: float = 1.0
    n_iter: int = 0
    converged: bool = False
    fit_method: str = ""
    label_source: str = ""
    reader_backend: str = ""
    dataset_run_id: str = ""
    n_train: int = 0
    n_train_positive: int = 0
    split_metadata: dict = field(default_factory=dict)
    notes: str = ""

    # -- internals ---------------------------------------------------------

    def _prepare(self, X, fit=False):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"design matrix must be 2-D, got shape {X.shape}")
        if fit:
            # A feature that is missing in *every* training row yields an
            # all-NaN slice; that is a legitimate state (see the
            # gauge_pixel_occupancy case), so the median falls back to 0 and the
            # feature's missing-indicator carries the information instead.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
            self.medians = np.where(np.isfinite(med), med, 0.0)
        if self.medians is None:
            raise RuntimeError("model has no imputation medians; fit or load it first")

        filled = np.where(np.isfinite(X), X, self.medians[None, :])

        if fit:
            self.mean = filled.mean(axis=0)
            std = filled.std(axis=0)
            # A constant column carries no information; scaling it by 1 leaves
            # it at exactly 0 after centring instead of exploding to inf.
            self.std = np.where(std > 1e-12, std, 1.0)
        return (filled - self.mean[None, :]) / self.std[None, :]

    # -- fitting -----------------------------------------------------------

    def fit(self, X, y, l2=1.0, max_iter=100, tol=1e-8):
        """Fit on design matrix ``X`` and binary labels ``y``."""
        y = np.asarray(y, dtype=np.float64).ravel()
        Xs = self._prepare(X, fit=True)
        n, d = Xs.shape
        if n != y.size:
            raise ValueError(f"X has {n} rows but y has {y.size} entries")
        if n == 0:
            raise ValueError("cannot fit a calibration model on zero observations")
        classes = np.unique(y)
        if classes.size < 2:
            raise ValueError(
                f"cannot fit a calibration model on a single class (all y == {classes[0]!r}); "
                "collect observations spanning both correct and incorrect readings"
            )

        self.l2 = float(l2)
        A = np.column_stack([Xs, np.ones(n)])          # last column = intercept
        w = np.zeros(d + 1, dtype=np.float64)
        penalty = np.full(d + 1, self.l2)
        penalty[-1] = 0.0                              # never regularize the intercept

        self.fit_method = "irls"
        self.converged = False
        for it in range(1, max_iter + 1):
            p = sigmoid(A @ w)
            grad = A.T @ (p - y) + penalty * w
            s = np.clip(p * (1.0 - p), 1e-9, None)
            H = (A * s[:, None]).T @ A + np.diag(penalty)
            try:
                step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                self.fit_method = "gradient_descent"
                w, it_gd, ok = self._fit_gradient(A, y, penalty, max_iter, tol)
                self.n_iter, self.converged = it_gd, ok
                break
            w_new = w - step
            if not np.all(np.isfinite(w_new)):
                self.fit_method = "gradient_descent"
                w, it_gd, ok = self._fit_gradient(A, y, penalty, max_iter, tol)
                self.n_iter, self.converged = it_gd, ok
                break
            delta = float(np.max(np.abs(w_new - w)))
            w = w_new
            self.n_iter = it
            if delta < tol:
                self.converged = True
                break

        self.coef = w[:-1].copy()
        self.intercept = float(w[-1])
        self.n_train = int(n)
        self.n_train_positive = int((y > 0.5).sum())
        return self

    def _fit_gradient(self, A, y, penalty, max_iter, tol):
        """Plain gradient descent with backtracking -- the ill-conditioned fallback."""
        w = np.zeros(A.shape[1], dtype=np.float64)
        lr = 1.0 / max(np.linalg.norm(A, ord=2) ** 2 / len(y), 1e-9)
        for it in range(1, max_iter * 20 + 1):
            p = sigmoid(A @ w)
            grad = (A.T @ (p - y)) / len(y) + penalty * w / len(y)
            w_new = w - lr * grad
            if not np.all(np.isfinite(w_new)):
                lr *= 0.5
                continue
            delta = float(np.max(np.abs(w_new - w)))
            w = w_new
            if delta < tol:
                return w, it, True
        return w, max_iter * 20, False

    # -- prediction --------------------------------------------------------

    def decision_function(self, X):
        Xs = self._prepare(X, fit=False)
        if self.coef is None:
            raise RuntimeError("model is not fitted")
        return Xs @ self.coef + self.intercept

    def predict_proba(self, X):
        """``P(correct reading)`` per row, guaranteed finite and in ``[0, 1]``."""
        return np.clip(sigmoid(self.decision_function(X)), 0.0, 1.0)

    def predict_from_columns(self, columns):
        """Convenience: build the design matrix from raw columns, then predict."""
        X, names = build_design_matrix(columns, self.schema)
        if tuple(names) != tuple(self.column_names):
            raise ValueError(
                f"column mismatch: model expects {self.column_names}, got {tuple(names)}"
            )
        return self.predict_proba(X)

    def coefficients(self):
        """``{column: coefficient}`` in standardized-feature units, plus the intercept."""
        out = {name: float(c) for name, c in zip(self.column_names, self.coef)}
        out["__intercept__"] = float(self.intercept)
        return out

    # -- persistence -------------------------------------------------------

    def model_id(self):
        payload = json.dumps(self._param_block(), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def _param_block(self):
        return {
            "schema": self.schema.to_dict() if self.schema else None,
            "column_names": list(self.column_names),
            "medians": [float(v) for v in np.asarray(self.medians).ravel()],
            "mean": [float(v) for v in np.asarray(self.mean).ravel()],
            "std": [float(v) for v in np.asarray(self.std).ravel()],
            "coef": [float(v) for v in np.asarray(self.coef).ravel()],
            "intercept": float(self.intercept),
            "l2": float(self.l2),
        }

    def to_dict(self):
        payload = self._param_block()
        payload.update({
            "model_id": self.model_id(),
            "n_iter": int(self.n_iter),
            "converged": bool(self.converged),
            "fit_method": self.fit_method,
            "label_source": self.label_source,
            "reader_backend": self.reader_backend,
            "dataset_run_id": self.dataset_run_id,
            "n_train": int(self.n_train),
            "n_train_positive": int(self.n_train_positive),
            "split_metadata": self.split_metadata,
            "notes": self.notes,
            "target": "P(correct gauge reading)",
            "disclaimer": (
                "Probabilities are calibrated against the label source named above. "
                "When label_source is a proxy backend these are NOT actual "
                "gauge-reading performance."
            ),
        })
        return payload

    def save(self, path):
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=_json_default)
        return path

    @staticmethod
    def from_dict(payload):
        model = LogisticCalibrator(
            schema=FeatureSchema.from_dict(payload["schema"]) if payload.get("schema") else None,
            column_names=tuple(payload["column_names"]),
            medians=np.asarray(payload["medians"], dtype=np.float64),
            mean=np.asarray(payload["mean"], dtype=np.float64),
            std=np.asarray(payload["std"], dtype=np.float64),
            coef=np.asarray(payload["coef"], dtype=np.float64),
            intercept=float(payload["intercept"]),
            l2=float(payload.get("l2", 1.0)),
            n_iter=int(payload.get("n_iter", 0)),
            converged=bool(payload.get("converged", False)),
            fit_method=payload.get("fit_method", ""),
            label_source=payload.get("label_source", ""),
            reader_backend=payload.get("reader_backend", ""),
            dataset_run_id=payload.get("dataset_run_id", ""),
            n_train=int(payload.get("n_train", 0)),
            n_train_positive=int(payload.get("n_train_positive", 0)),
            split_metadata=payload.get("split_metadata", {}),
            notes=payload.get("notes", ""),
        )
        return model

    @staticmethod
    def load(path):
        with open(path) as f:
            return LogisticCalibrator.from_dict(json.load(f))


class PlattScaler:
    """1-D logistic recalibration of an existing score.

    Lets an uncalibrated hand-tuned score be compared on Brier/log-loss/ECE
    without those metrics simply punishing it for not being a probability.
    """

    def __init__(self):
        self.a = 1.0
        self.b = 0.0

    def fit(self, scores, y, l2=1e-6, max_iter=200):
        s = np.asarray(scores, dtype=np.float64).reshape(-1, 1)
        s = np.where(np.isfinite(s), s, 0.0)
        model = LogisticCalibrator(
            schema=FeatureSchema(name="platt", features=("score",)),
            column_names=("score",),
        )
        model.fit(s, y, l2=l2, max_iter=max_iter)
        self._model = model
        self.a = float(model.coef[0])
        self.b = float(model.intercept)
        return self

    def predict_proba(self, scores):
        s = np.asarray(scores, dtype=np.float64).reshape(-1, 1)
        s = np.where(np.isfinite(s), s, 0.0)
        return self._model.predict_proba(s)


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------

def auroc(y_true, scores):
    """Area under the ROC curve, ties handled by mid-rank.

    Returns ``nan`` when only one class is present -- undefined, not 0.5.  The
    caller reports it as ``null`` rather than inventing a number.
    """
    y = np.asarray(y_true, dtype=np.float64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    good = np.isfinite(s)
    y, s = y[good], s[good]
    n_pos = float((y > 0.5).sum())
    n_neg = float((y <= 0.5).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    sorted_s = s[order]
    i = 0
    while i < len(sorted_s):
        j = i
        while j + 1 < len(sorted_s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y > 0.5].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def brier_score(y_true, probabilities):
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(probabilities, dtype=np.float64).ravel()
    if y.size == 0:
        return float("nan")
    return float(np.mean((p - y) ** 2))


def log_loss(y_true, probabilities, eps=1e-12):
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.clip(np.asarray(probabilities, dtype=np.float64).ravel(), eps, 1.0 - eps)
    if y.size == 0:
        return float("nan")
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def reliability_bins(y_true, probabilities, n_bins=10):
    """Equal-width reliability bins.  Empty bins are reported with ``count = 0``."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(probabilities, dtype=np.float64).ravel()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p < hi) if i < n_bins - 1 else (p >= lo) & (p <= hi)
        count = int(mask.sum())
        out.append({
            "bin_lower": float(lo), "bin_upper": float(hi), "count": count,
            "mean_predicted": float(p[mask].mean()) if count else None,
            "observed_rate": float(y[mask].mean()) if count else None,
        })
    return out


def expected_calibration_error(y_true, probabilities, n_bins=10):
    """Count-weighted mean gap between predicted probability and observed rate."""
    bins = reliability_bins(y_true, probabilities, n_bins)
    n = sum(b["count"] for b in bins)
    if n == 0:
        return float("nan")
    return float(sum(
        b["count"] / n * abs(b["mean_predicted"] - b["observed_rate"])
        for b in bins if b["count"]
    ))


def precision_recall_f1(y_true, probabilities, threshold=0.5):
    y = np.asarray(y_true, dtype=np.float64).ravel() > 0.5
    pred = np.asarray(probabilities, dtype=np.float64).ravel() >= threshold
    tp = float((y & pred).sum())
    fp = float((~y & pred).sum())
    fn = float((y & ~pred).sum())
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    if math.isnan(precision) or math.isnan(recall) or (precision + recall) == 0:
        f1 = float("nan")
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1,
            "true_positives": int(tp), "false_positives": int(fp),
            "false_negatives": int(fn)}


def accuracy_at(y_true, probabilities, threshold=0.5):
    y = np.asarray(y_true, dtype=np.float64).ravel() > 0.5
    pred = np.asarray(probabilities, dtype=np.float64).ravel() >= threshold
    if y.size == 0:
        return float("nan")
    return float((y == pred).mean())


def evaluate_probabilities(y_true, probabilities, threshold=0.5, n_bins=10):
    """Full metric block for one scorer on one split.

    ``n`` and ``n_positive`` sit next to every metric on purpose: with only 30
    gauges to group by, a metric without its sample size is not interpretable.
    """
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(probabilities, dtype=np.float64).ravel()
    au = auroc(y, p)
    prf = precision_recall_f1(y, p, threshold)
    return {
        "n": int(y.size),
        "n_positive": int((y > 0.5).sum()),
        "base_rate": float(y.mean()) if y.size else float("nan"),
        "auroc": None if math.isnan(au) else au,
        "auroc_defined": not math.isnan(au),
        "brier": brier_score(y, p),
        "log_loss": log_loss(y, p),
        "expected_calibration_error": expected_calibration_error(y, p, n_bins),
        "reliability_bins": reliability_bins(y, p, n_bins),
        "threshold": float(threshold),
        "accuracy": accuracy_at(y, p, threshold),
        "precision": prf["precision"],
        "recall": prf["recall"],
        "f1": prf["f1"],
        "true_positives": prf["true_positives"],
        "false_positives": prf["false_positives"],
        "false_negatives": prf["false_negatives"],
    }


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

def geometric_readability_baseline(columns, cfg=None):
    """The existing hand-tuned geometric score, recomputed for comparison.

    Delegates to :mod:`readability` so this is genuinely the incumbent formula
    rather than a re-implementation that might drift from it.
    """
    from readability import (  # local import keeps the module standalone-importable
        ReadabilityConfig, compute_angle_quality, compute_size_quality,
    )

    cfg = cfg or ReadabilityConfig()
    fov = np.asarray(columns["fov_visible"], dtype=np.float64)
    ray = np.asarray(columns["ray_visible"], dtype=np.float64)
    angle_q = compute_angle_quality(
        np.asarray(columns["view_angle_deg"], dtype=np.float64),
        cfg.min_angle_deg, cfg.max_angle_deg)
    size_q = compute_size_quality(
        np.asarray(columns["projected_diameter_px"], dtype=np.float64),
        cfg.min_size_px, cfg.max_size_px)
    return fov * ray * size_q * angle_q


def _finite_or(values, fill):
    v = np.asarray(values, dtype=np.float64)
    return np.where(np.isfinite(v), v, fill)


def baseline_scores(columns, cfg=None):
    """The three required baselines, as raw (uncalibrated) scores.

    1. the existing hand-tuned geometric readability score,
    2. visible fraction only,
    3. projected size only.
    """
    return {
        "geometric_readability_score": geometric_readability_baseline(columns, cfg),
        "visible_fraction_only": _finite_or(columns.get("visible_fraction", np.nan), 0.0),
        "projected_size_only": _finite_or(columns.get("projected_diameter_px", np.nan), 0.0),
    }


# ---------------------------------------------------------------------------
# Placement matrix export
# ---------------------------------------------------------------------------

CALIBRATED_MATRIX_THRESHOLD_SEMANTICS = (
    "P is the model's expected probability of a CORRECT GAUGE READING per "
    "(pose, gauge). A selection threshold tau applied to this matrix means "
    "'P(correct reading) >= tau'. This is NOT the fractional visible area used "
    "by visibility_export.npz -- do not mix the two matrices or reuse a tau "
    "tuned for one on the other."
)


def geometric_columns_for_matrix(ray_export, gauge_centers, gauge_diameter_m,
                                 gauge_normals, cfg, visible_fraction=None):
    """Flattened per-(pose, gauge) geometry columns for the whole candidate set.

    Reuses :mod:`readability`'s own geometry functions so the exported matrix is
    derived exactly the way the training rows were, rather than by a parallel
    implementation that could drift.
    """
    from readability import (
        compute_distance, compute_fov_visibility, compute_projected_size_px,
        compute_view_angle_deg,
    )

    positions = np.asarray(ray_export.positions, dtype=np.float64)
    yaws = np.asarray(ray_export.yaws, dtype=np.float64)
    centers = np.asarray(gauge_centers, dtype=np.float64)

    fov = compute_fov_visibility(positions, yaws, centers, cfg)
    distance = compute_distance(positions, centers)
    angle = compute_view_angle_deg(positions, centers, gauge_normals)
    size = compute_projected_size_px(distance, gauge_diameter_m,
                                     cfg.fov_y_deg, cfg.image_height_px)
    ray = np.asarray(ray_export.ray_visible, dtype=np.float64)

    n_poses, n_gauges = ray.shape
    if visible_fraction is None:
        vf = np.full((n_poses, n_gauges), np.nan)
    else:
        vf = np.asarray(visible_fraction, dtype=np.float64)
        if vf.shape != (n_poses, n_gauges):
            raise ValueError(
                f"visible_fraction has shape {vf.shape}, expected {(n_poses, n_gauges)}")

    return {
        "fov_visible": fov.astype(np.float64).ravel(),
        "ray_visible": ray.ravel(),
        "visible_fraction": vf.ravel(),
        "projected_diameter_px": size.ravel(),
        "view_angle_deg": angle.ravel(),
        "distance_m": distance.ravel(),
    }, (n_poses, n_gauges)


def predict_readability_matrix(model: LogisticCalibrator, ray_export, gauge_centers,
                               gauge_diameter_m, gauge_normals, cfg,
                               visible_fraction=None, zero_outside_fov=True):
    """``(n_poses, n_gauges) float32`` expected correct-reading probability.

    ``zero_outside_fov`` forces P to 0 where the gauge is not in frame.  The
    model never sees an out-of-frame training row (nothing can be rendered
    there), so extrapolating into that region would be unsupported; zeroing it
    is the honest choice and is recorded in the exported metadata.
    """
    columns, shape = geometric_columns_for_matrix(
        ray_export, gauge_centers, gauge_diameter_m, gauge_normals, cfg, visible_fraction)
    X, names = build_design_matrix(columns, model.schema)
    if tuple(names) != tuple(model.column_names):
        raise ValueError(
            f"column mismatch: model expects {model.column_names}, built {tuple(names)}")
    p = model.predict_proba(X).reshape(shape)
    if zero_outside_fov:
        p = p * columns["fov_visible"].reshape(shape)
    return p.astype(np.float32)


def save_calibrated_matrix(path, P, ray_export, model: LogisticCalibrator,
                           zero_outside_fov=True, extra=None):
    """Write ``calibrated_readability_matrix.npz`` with full provenance."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    payload = {
        "P": np.asarray(P, dtype=np.float32),
        "gauge_paths": np.asarray(ray_export.gauge_paths),
        "positions": np.asarray(ray_export.positions, dtype=np.float64),
        "yaws": np.asarray(ray_export.yaws, dtype=np.float64),
        "pos_ids": np.asarray(ray_export.pos_ids, dtype=np.int64),
        "unique_positions": np.asarray(ray_export.unique_positions, dtype=np.float64),
        "label_source": np.asarray(model.label_source or "unknown"),
        "reader_backend": np.asarray(model.reader_backend or "unknown"),
        "model_id": np.asarray(model.model_id()),
        "schema_name": np.asarray(model.schema.name if model.schema else "unknown"),
        "dataset_run_id": np.asarray(model.dataset_run_id or ""),
        "zero_outside_fov": np.asarray(bool(zero_outside_fov)),
        "threshold_semantics": np.asarray(CALIBRATED_MATRIX_THRESHOLD_SEMANTICS),
        "is_proxy_label_source": np.asarray(
            (model.reader_backend or "") in PROXY_BACKEND_NAMES),
    }
    for k, v in (extra or {}).items():
        payload[k] = np.asarray(v)
    np.savez_compressed(path, **payload)
    return path


@dataclass
class CalibratedMatrix:
    """Loaded ``calibrated_readability_matrix.npz``."""

    P: np.ndarray
    gauge_paths: np.ndarray
    positions: np.ndarray
    yaws: np.ndarray
    pos_ids: np.ndarray
    unique_positions: np.ndarray
    label_source: str = "unknown"
    reader_backend: str = "unknown"
    model_id: str = ""
    schema_name: str = ""
    dataset_run_id: str = ""
    zero_outside_fov: bool = True
    threshold_semantics: str = CALIBRATED_MATRIX_THRESHOLD_SEMANTICS
    is_proxy_label_source: bool = True

    @property
    def n_poses(self):
        return self.P.shape[0]

    @property
    def n_gauges(self):
        return self.P.shape[1]

    def provenance_banner(self):
        """Multi-line banner the selection workflow prints before using ``P``."""
        kind = ("PROXY-READER labels (NOT actual gauge-reading performance)"
                if self.is_proxy_label_source
                else f"reader backend {self.reader_backend!r} on rendered imagery")
        return (
            "=== Calibrated readability matrix ===\n"
            f"  shape:            {self.n_poses} poses x {self.n_gauges} gauges\n"
            f"  label source:     {self.label_source} -- {kind}\n"
            f"  reader backend:   {self.reader_backend}\n"
            f"  model:            {self.model_id} (schema {self.schema_name})\n"
            f"  dataset run:      {self.dataset_run_id or 'unrecorded'}\n"
            f"  threshold:        tau now means P(correct reading) >= tau\n"
            f"  NOTE: {self.threshold_semantics}"
        )


def load_calibrated_matrix(path):
    with np.load(path, allow_pickle=False) as data:
        def scalar(key, default=""):
            return str(data[key]) if key in data else default

        def flag(key, default=True):
            return bool(data[key]) if key in data else default

        return CalibratedMatrix(
            P=data["P"],
            gauge_paths=data["gauge_paths"],
            positions=data["positions"],
            yaws=data["yaws"],
            pos_ids=data["pos_ids"],
            unique_positions=data["unique_positions"],
            label_source=scalar("label_source", "unknown"),
            reader_backend=scalar("reader_backend", "unknown"),
            model_id=scalar("model_id"),
            schema_name=scalar("schema_name"),
            dataset_run_id=scalar("dataset_run_id"),
            zero_outside_fov=flag("zero_outside_fov", True),
            threshold_semantics=scalar("threshold_semantics",
                                       CALIBRATED_MATRIX_THRESHOLD_SEMANTICS),
            is_proxy_label_source=flag("is_proxy_label_source", True),
        )
