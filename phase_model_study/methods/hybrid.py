"""
Wavelet + PCA hybrid (methods guide 5.4): Devika's SWT denoising and our PCA, chained.

    swt_pca   order "swt_first" (the guide's ordering A): her SWT on every subcarrier, then PCA
              across subcarriers.
              order "pca_first" (ordering B): PCA first, then her SWT only on the kept
              components' time series, then back to subcarriers.

Both parts are the real methods, not copies: SWT is her SWTDenoise from
vendor/comparison_methods/baselines.py (tag swt-v1), PCA is our PCADenoise. The hybrid takes
the settings of both, under the same names. With the SWT threshold at 0 (and the slowest band
kept), SWT changes nothing and the hybrid is exactly PCA; with PCA keeping every component in
order "swt_first", it is exactly SWT (both tested).

Search ranges and the reasons: configs/search_spaces/swt_pca.yaml and docs/our_methods.md.
"""

import numpy as np

from methods.pca_family import PCADenoise, _check_theta
from vendor.comparison_methods.base import Method
from vendor.comparison_methods.baselines import SWTDenoise

ORDERS = ("swt_first", "pca_first")


class SWTPCAHybrid(Method):
    """SWT denoising in time plus PCA across subcarriers.

    Settings:
      order          "swt_first" or "pca_first" (see the module text).
      wavelet, level, thr_scale, drop_approx
                     passed to Devika's SWTDenoise unchanged.
      rule, n_components, energy, floor_scale, drop_first, scale
                     passed to our PCADenoise unchanged.
    With "pca_first", if PCA keeps no component the output is the column means (flat), as for
    PCA alone; SWT is then not run (it needs at least one column).
    """

    name = "swt_pca"

    def __init__(self, order, wavelet, level, thr_scale, drop_approx,
                 rule, n_components, energy, floor_scale, drop_first, scale):
        super().__init__(order=order, wavelet=wavelet, level=level, thr_scale=thr_scale,
                         drop_approx=drop_approx, rule=rule, n_components=n_components,
                         energy=energy, floor_scale=floor_scale, drop_first=drop_first, scale=scale)
        if order not in ORDERS:
            raise ValueError(f"order must be one of {ORDERS}.")
        self.order = order
        self.swt = SWTDenoise(wavelet=wavelet, level=level, thr_scale=thr_scale,
                              drop_approx=drop_approx)
        self.pca = PCADenoise(rule=rule, n_components=n_components, energy=energy,
                              floor_scale=floor_scale, drop_first=drop_first, scale=scale)

    def extract_human(self, theta, fs, aux=None):
        x = _check_theta(theta, fs)
        if self.order == "swt_first":
            return self.pca.extract_human(self.swt.extract_human(x, fs), fs)
        mean, s, scores, rows = self.pca.decompose(x)
        if scores.shape[1] == 0:
            return np.zeros_like(x) + mean
        return (self.swt.extract_human(scores, fs) @ rows) * s + mean
