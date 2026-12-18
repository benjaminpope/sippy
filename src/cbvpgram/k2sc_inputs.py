"""Optional thin wrapper producing basis-builder input from k2sc (NOT a dependency).

k2sc needs roughly 17 GB per star, so this module only imports it lazily, when called. Branch
``v2-dev`` of k2sc: ``k2sc.detrend_array(time, flux, x=, y=, quality=, mission='TESS', splits='auto')``
returns an object with ``tr_time`` (time-trend GP component) and ``tr_position`` (position component).
Untested here beyond the import guard. The three inputs scoped on real data:

* raw SAP flux of the ensemble (``kind='sap'``; no k2sc needed),
* the k2sc time-trend component (``kind='time_trend'``),
* the k2sc position-corrected flux, ``SAP - (tr_position - median)`` (``kind='position_corrected'``).
"""
from __future__ import annotations

import numpy as np

__all__ = ["k2sc_available", "relative_flux", "k2sc_relative_flux"]


def k2sc_available() -> bool:
    try:
        import k2sc  # noqa: F401
    except ImportError:
        return False
    return True


def relative_flux(component, sap, valid) -> np.ndarray:
    """``component / median(sap)`` minus its median, over ``valid`` cadences; NaN elsewhere."""
    component, sap, valid = (np.asarray(a) for a in (component, sap, valid))
    r = component / np.median(sap[valid])
    out = r - np.median(r[valid])
    return np.where(valid, out, np.nan)


def k2sc_relative_flux(time, flux, x, y, quality, kind="time_trend", **kwargs) -> np.ndarray:
    """Run k2sc on one star and return the chosen component as relative flux (n_cad,).

    ``x``, ``y`` are per-star centroids or a pointing proxy (the scoping used TESS POS_CORR).
    Stack the results over stars to form the ``flux`` matrix for :func:`cbvpgram.build_basis`.
    """
    time, flux = np.asarray(time, float), np.asarray(flux, float)
    if kind == "sap":
        valid = np.isfinite(flux) & (np.asarray(quality) == 0)
        return relative_flux(flux, flux, valid)
    try:
        import k2sc
    except ImportError as exc:
        raise ImportError("k2sc is not installed (optional; branch v2-dev, ~17 GB per star)") from exc
    res = k2sc.detrend_array(time, flux, x=x, y=y, quality=quality, mission="TESS", splits="auto", **kwargs)
    valid = np.isfinite(flux) & (np.asarray(quality) == 0) & np.isfinite(res.tr_time) & np.isfinite(res.tr_position)
    if kind == "time_trend":
        comp = res.tr_time
    elif kind == "position_corrected":
        comp = flux - (res.tr_position - np.median(res.tr_position[valid]))
    else:
        raise ValueError("kind must be 'sap', 'time_trend' or 'position_corrected'")
    return relative_flux(comp, flux, valid)
