"""
Registry of Devika's methods for our runner, tuner and classifier: --registry vendor.comparison_registry
(or methods.registry, which serves hers and ours together).

Importing her modules registers each method in her base._METHODS (name -> class); METHODS is
that same table, so names are exactly hers (identity, butterworth_bandpass, stft_mask,
hg_projection, hg_sparse, swt_denoise).

DEFAULTS holds each method's starting settings: her YAML (vendor/comparison_configs/
baseline_config.yaml) where it has an entry, otherwise the default values in her class's
__init__ (swt_denoise and hg_sparse have no YAML entry yet; FILL_IN holds the one value that
neither of the two gives). The runner and classifier use them
when no --params are given, and the tuner uses them as its first trial and for any setting the
search space leaves out. DEFAULT_SOURCE says which of the two each method's start came from.

When she adds or changes a method: copy her files into vendor/ again (headers say how), and add
a search space in configs/search_spaces/<name>.yaml.
"""

import inspect
from pathlib import Path

import yaml

from vendor.comparison_methods import base
from vendor.comparison_methods import baselines  # noqa: F401  (registers her methods)

METHODS = base._METHODS


def class_defaults(cls, fill_in=None):
    """Default values of cls.__init__ (fill_in: values for settings without one), or None if one is missing."""
    fill_in = fill_in or {}
    params = [p for name, p in inspect.signature(cls.__init__).parameters.items() if name != "self"]
    if any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) or (p.default is p.empty and p.name not in fill_in)
           for p in params):
        return None
    return {p.name: fill_in.get(p.name, p.default) for p in params}


_CONFIG = Path(__file__).parent / "comparison_configs" / "baseline_config.yaml"
DEFAULTS = {name: dict(p) for name, p in (yaml.safe_load(_CONFIG.read_text()) or {}).items()}
DEFAULT_SOURCE = {name: "yaml" for name in DEFAULTS}
if "identity" not in DEFAULTS:                 # takes no settings
    DEFAULTS["identity"], DEFAULT_SOURCE["identity"] = {}, "none"

_missing = sorted(set(DEFAULTS) - set(METHODS))
if _missing:
    raise ImportError(f"starting settings for methods that are not registered: {_missing}")

# Settings that have no default in her class and no entry in her YAML yet. Used only while that is so:
# hg_sparse starts where her YAML starts hg_projection.
FILL_IN = {"hg_sparse": {"f_max_hz": 20.0}}

for _name, _cls in METHODS.items():
    if _name not in DEFAULTS:
        _start = class_defaults(_cls, FILL_IN.get(_name, {}))
        if _start is not None:
            DEFAULTS[_name] = _start
            DEFAULT_SOURCE[_name] = "class"
