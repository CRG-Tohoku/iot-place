"""Make legacy ``omni.isaac.*`` imports work on Isaac Sim 5.x.

``util.py`` imports the ``omni.isaac.core`` namespace at module scope::

    from omni.isaac.core.utils.prims import create_prim
    from omni.isaac.core.utils.stage import is_stage_loading
    from omni.isaac.sensor import Camera
    from omni.isaac.core.objects import DynamicCuboid
    from omni.isaac.core import World
    import omni.isaac.core.utils.numpy.rotations as rot_utils

That namespace was removed in Isaac Sim 5.x (this host runs 5.2), so importing
``util`` -- and therefore ``gauge_exp_4.py``, ``gauge_exp_8_sensitivity.py`` and
``diagnose_occlusion.py`` -- aborts before any work happens.  The modules still
exist, renamed:

    omni.isaac.core.utils.*  ->  isaacsim.core.utils.*      (extsDeprecated)
    omni.isaac.core.objects  ->  isaacsim.core.api.objects  (extsDeprecated)
    omni.isaac.core          ->  isaacsim.core.api          (extsDeprecated)
    omni.isaac.sensor        ->  isaacsim.sensors.camera

Importing this module **before** ``util`` registers the legacy names in
``sys.modules`` pointing at the modern implementations, so the old import lines
resolve unchanged.  No project file is edited; this is a compatibility layer, not
a rewrite.

Usage, inside an Isaac Sim script *after* ``SimulationApp`` has started::

    import isaac_compat
    isaac_compat.install()
    from util import compute_ray_visibility      # now works

:func:`install` is idempotent, reports exactly what it aliased, and **never
stubs a missing module** -- a name with no 5.x equivalent is reported in
``missing`` so the caller can say which functionality is unavailable instead of
failing later on a silently empty module.
"""

import importlib
import sys
import types

#: legacy module name -> modern module name.  Order matters: parents first.
ALIASES = (
    ("omni.isaac.core.utils", "isaacsim.core.utils"),
    ("omni.isaac.core.utils.prims", "isaacsim.core.utils.prims"),
    ("omni.isaac.core.utils.stage", "isaacsim.core.utils.stage"),
    ("omni.isaac.core.utils.extensions", "isaacsim.core.utils.extensions"),
    ("omni.isaac.core.utils.bounds", "isaacsim.core.utils.bounds"),
    ("omni.isaac.core.utils.mesh", "isaacsim.core.utils.mesh"),
    ("omni.isaac.core.utils.semantics", "isaacsim.core.utils.semantics"),
    ("omni.isaac.core.utils.rotations", "isaacsim.core.utils.rotations"),
    ("omni.isaac.core.utils.numpy", "isaacsim.core.utils.numpy"),
    ("omni.isaac.core.utils.numpy.rotations", "isaacsim.core.utils.numpy.rotations"),
    ("omni.isaac.core.objects", "isaacsim.core.api.objects"),
    ("omni.isaac.core.materials", "isaacsim.core.api.materials"),
    ("omni.isaac.core.prims", "isaacsim.core.prims"),
    ("omni.isaac.core", "isaacsim.core.api"),
    ("omni.isaac.sensor", "isaacsim.sensors.camera"),
)

_INSTALLED = False
_REPORT = {"aliased": [], "missing": [], "already_present": []}

#: Namespace placeholders this module created itself.  They must be replaceable:
#: creating ``omni.isaac.core`` as an empty parent while aliasing
#: ``omni.isaac.core.utils`` would otherwise shadow the real
#: ``isaacsim.core.api`` and make ``from omni.isaac.core import World`` fail with
#: "unknown location".
_STUBS = set()


def _ensure_namespace(name):
    """Create an empty parent namespace module if it does not exist yet."""
    if name in sys.modules:
        return sys.modules[name]
    module = types.ModuleType(name)
    module.__path__ = []                      # mark as a package
    sys.modules[name] = module
    _STUBS.add(name)
    parent, _, leaf = name.rpartition(".")
    if parent:
        setattr(_ensure_namespace(parent), leaf, module)
    return module


def install(verbose=True):
    """Alias the legacy ``omni.isaac.*`` names onto their 5.x equivalents.

    Idempotent.  Returns a report dict with ``aliased``, ``missing`` and
    ``already_present`` lists.  A legacy name that already resolves (i.e. an
    older Isaac Sim where ``omni.isaac`` is real) is left completely alone.
    """
    global _INSTALLED
    if _INSTALLED:
        return _REPORT

    # Parent-first: aliasing a child creates its parent as an empty stub, and a
    # stub registered before the parent's own alias would shadow the real module.
    for legacy, modern in sorted(ALIASES, key=lambda pair: pair[0].count(".")):
        # Never shadow a real module: on Isaac Sim <= 4.x these genuinely exist.
        # A placeholder we created ourselves is not a real module and is replaced.
        if legacy in sys.modules and legacy not in _STUBS:
            _REPORT["already_present"].append(legacy)
            continue
        try:
            module = importlib.import_module(modern)
        except Exception as exc:                # noqa: BLE001 -- report, never stub
            _REPORT["missing"].append((legacy, modern, f"{type(exc).__name__}: {exc}"))
            continue

        sys.modules[legacy] = module
        _STUBS.discard(legacy)
        parent, _, leaf = legacy.rpartition(".")
        if parent:
            setattr(_ensure_namespace(parent), leaf, module)
        _REPORT["aliased"].append((legacy, modern))

    _INSTALLED = True
    if verbose:
        print(f"[isaac_compat] aliased {len(_REPORT['aliased'])} legacy modules, "
              f"{len(_REPORT['missing'])} unavailable, "
              f"{len(_REPORT['already_present'])} already present")
        for legacy, modern, err in _REPORT["missing"]:
            print(f"[isaac_compat]   UNAVAILABLE {legacy} -> {modern} ({err})")
    return _REPORT


def report():
    """The last :func:`install` report, or an empty one if never installed."""
    return _REPORT


def add_update_semantics(prim, semantic_label, type_label="class"):
    """4.x-signature shim for the removed ``omni.isaac.core.utils.semantics``
    function of the same name.

    Module aliasing (:func:`install`) cannot fix this one: the replacement
    lives at the same import path (``isaacsim.core.utils.semantics``) but
    under a different name and a different signature --
    ``add_labels(prim, labels: list[str], instance_name="class")`` -- so a
    plain alias would still raise ``ImportError``. This wraps the new call
    with the old one's argument shape, for callers (``gauge_exp_5_render.py``,
    ``gauge_exp_7_verify_selection.py``) written against the 4.x signature.
    """
    from isaacsim.core.utils.semantics import add_labels
    add_labels(prim, [semantic_label], instance_name=type_label)
