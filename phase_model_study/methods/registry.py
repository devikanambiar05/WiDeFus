"""
All benchmark methods in one registry: Devika's (vendor/comparison_methods) and ours
(methods/pca_family.py and methods/hybrid.py). Use it with --registry methods.registry in the runner, tuner and
classifier, so every method is run by the same code.

METHODS: name -> class. DEFAULTS: name -> starting settings, hers from her YAML and ours from
configs/our_methods.yaml. A name used on both sides is an error, not a silent override.
"""

from pathlib import Path

import yaml

from methods.hybrid import SWTPCAHybrid
from methods.pca_family import PCADenoise, RobustPCA, SSADenoise
from vendor.comparison_registry import DEFAULTS as HER_DEFAULTS, METHODS as HER_METHODS

OURS = {cls.name: cls for cls in (PCADenoise, RobustPCA, SSADenoise, SWTPCAHybrid)}

_clash = sorted(set(OURS) & set(HER_METHODS))
if _clash:
    raise ImportError(f"method names used by both Devika's and our code: {_clash}")

METHODS = {**HER_METHODS, **OURS}

_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "our_methods.yaml"
OUR_DEFAULTS = {name: dict(p) for name, p in (yaml.safe_load(_CONFIG.read_text()) or {}).items()}
if set(OUR_DEFAULTS) != set(OURS):
    raise ImportError(f"configs/our_methods.yaml must hold exactly {sorted(OURS)}, "
                      f"it holds {sorted(OUR_DEFAULTS)}")

DEFAULTS = {**HER_DEFAULTS, **OUR_DEFAULTS}
