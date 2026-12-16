"""
Registry of Devika's methods for our runner, tuner and classifier: --registry vendor.comparison_registry

Importing her modules registers each method in her base._METHODS (name -> class); METHODS is
that same table, so names are exactly hers (identity, butterworth_bandpass, ...). When she adds a
method, copy its file into vendor/comparison_methods/ and import it below.
"""

from vendor.comparison_methods import base
from vendor.comparison_methods import baselines  # noqa: F401  (registers butterworth_bandpass)

METHODS = base._METHODS
