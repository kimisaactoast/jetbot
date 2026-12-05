"""Load jetbot_core (the exact code the robot runs) and override parameters for an experiment.

Parameters live between the PARAMETERS BEGIN/END markers in jetbot_core.py, and some are derived from
others (QUARTER_TURN_TIME from ROTATION_TIME_360, ...). Overriding a value re-runs that whole block with the
chosen names pinned, so derived values follow, exactly as if you had edited the cell and re-run it.
"""
import ast
import importlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

_cores = {}     # module name -> (module, parameter block source)
_current = None


def _param_block(path):
    src = open(path).read()
    a = src.index("# === PARAMETERS BEGIN ===")
    b = src.index("# === PARAMETERS END ===")
    return src[a:b]


def load_core(overrides=None, name="jetbot_core"):
    """name: module to load, e.g. "jetbot_core" (synced from the notebook) or "variants.v19"."""
    global _current
    if name not in _cores:
        mod = importlib.import_module(name)
        _cores[name] = (mod, _param_block(mod.__file__))
    _core, _block = _cores[name]
    _current = _core
    tree = ast.parse(_block)
    overrides = dict(overrides or {})
    unknown = set(overrides)
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in overrides:
                key = "__override_" + name
                _core.__dict__[key] = overrides[name]
                node.value = ast.Name(id=key, ctx=ast.Load())
                unknown.discard(name)
    if unknown:
        raise KeyError("not parameters of jetbot_core: %s" % ", ".join(sorted(unknown)))
    ast.fix_missing_locations(tree)
    exec(compile(tree, "jetbot_core parameters", "exec"), _core.__dict__)
    return _core
