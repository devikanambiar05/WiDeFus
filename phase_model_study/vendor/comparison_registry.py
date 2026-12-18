"""
Registry of Devika's methods for our runner, tuner and classifier: --registry vendor.comparison_registry

Importing her modules registers each method in her base._METHODS (name -> class); METHODS is
that same table, so names are exactly hers (identity, butterworth_bandpass, stft_mask, ...).
DEFAULTS holds her starting settings from her YAML (vendor/comparison_configs/baseline_config.yaml):
the runner and classifier use them when no --params are given, and the tuner uses them as its
first trial and for any setting the search space leaves out.

When she adds a method: copy its file into vendor/comparison_methods/, import it below, copy her
YAML again, and add a search space in configs/search_spaces/<name>.yaml.
"""

from pathlib import Path

import yaml

from vendor.comparison_methods import base
from vendor.comparison_methods import baselines  # noqa: F401  (registers butterworth_bandpass, stft_mask)

METHODS = base._METHODS

_CONFIG = Path(__file__).parent / "comparison_configs" / "baseline_config.yaml"
DEFAULTS = {name: dict(p) for name, p in (yaml.safe_load(_CONFIG.read_text()) or {}).items()}
DEFAULTS.setdefault("identity", {})

_missing = sorted(set(DEFAULTS) - set(METHODS))
if _missing:
    raise ImportError(f"starting settings for methods that are not registered: {_missing}")
