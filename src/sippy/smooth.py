"""Gap-aware Savitzky-Golay low-pass filter for nuisance basis vectors.

Co-trending vectors carry their own cadence-to-cadence noise. On very bright stars with large slow
systematics, large fitted coefficients can inject that noise into the light curve at every
frequency. :func:`smooth_basis` applies a Savitzky-Golay low-pass filter independently within each
gap-free segment and optionally re-standardizes each column.

Time ``t`` is in **days** throughout this module, matching :mod:`sippy.ramps`.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from .ramps import split_segments

__all__ = ["smooth_basis"]


def smooth_basis(
    t,
    vectors,
    *,
    window_hours: float = 3.0,
    polyorder: int = 2,
    gap: float = 0.15,
    standardise: bool = False,
) -> np.ndarray:
    """Low-pass filter each column within each gap-free segment. Returns an array of the same shape as `vectors`.

    Parameters
    ----------
    t : array_like, shape (N,)
        Timestamps in days, sorted ascending and finite.
    vectors : array_like, shape (N, K) or (N,)
        Finite basis vector(s) to smooth. The input array is never modified.
    window_hours : float, default 3.0
        Smoothing window duration in hours. Converted to cadences using the median positive
        difference of ``t`` and incremented by 1 if even. Must exceed ``polyorder`` cadences.
    polyorder : int, default 2
        Polynomial order for :func:`scipy.signal.savgol_filter` (``mode="interp"``).
    gap : float, default 0.15
        Minimum gap in days separating independent segments (via :func:`sippy.split_segments`).
        Only gaps longer than ``gap`` days split the series; shorter gaps lie inside a segment and
        are filtered across as if the cadences were adjacent. Segments too short to filter are left
        unchanged.
    standardise : bool, default False
        By default (``False``), the smoothed vectors keep the scale of the input, so prior
        variances (``Lambda``) fitted for the unsmoothed basis remain appropriate. If ``True``,
        each column is centred on its mean and divided by its population standard deviation
        (``ddof=0``; columns with standard deviation below ``1e-12`` are returned as zeros),
        rescaling the basis so that any ``Lambda`` must be refitted on the rescaled basis.

    Returns
    -------
    np.ndarray
        Filtered float64 array with the same shape as ``vectors``.
    """
    if isinstance(gap, bool):
        raise ValueError("gap must be finite and positive")
    segments = split_segments(t, gap=gap, min_points=1)
    t_arr = np.asarray(t, dtype=float)

    v_arr = np.asarray(vectors, dtype=float)
    if v_arr.ndim not in (1, 2):
        raise ValueError("vectors must be a 1-D or 2-D array")
    if v_arr.shape[0] != t_arr.size:
        raise ValueError(f"vectors length ({v_arr.shape[0]}) must match t length ({t_arr.size})")
    if not np.all(np.isfinite(v_arr)):
        raise ValueError("vectors must be finite")

    if isinstance(window_hours, bool) or not np.isfinite(window_hours) or window_hours <= 0:
        raise ValueError("window_hours must be finite and positive")
    if isinstance(polyorder, bool) or not isinstance(polyorder, (int, np.integer)) or int(polyorder) < 0:
        raise ValueError("polyorder must be an integer >= 0")
    polyorder_int = int(polyorder)

    dt = np.diff(t_arr)
    pos_dt = dt[dt > 0]
    if pos_dt.size == 0:
        raise ValueError("t must contain at least two distinct timestamps to determine cadence")
    cadence = float(np.median(pos_dt))

    window_cadences = float(window_hours) / 24.0 / cadence
    if not np.isfinite(window_cadences):
        raise ValueError("window_hours is too large for the cadence of t")
    w = int(round(window_cadences))
    if w <= polyorder_int:
        raise ValueError(
            f"window_hours={window_hours} gives {w} cadences, "
            f"which must exceed polyorder={polyorder_int}"
        )
    if w % 2 == 0:
        w += 1

    is_1d = v_arr.ndim == 1
    out = v_arr[:, None].copy() if is_1d else v_arr.copy()

    if out.shape[1] > 0:
        for a, b in segments:
            n = b - a
            ww = min(w, n if n % 2 == 1 else n - 1)
            if ww <= polyorder_int:
                continue
            out[a:b] = savgol_filter(out[a:b], ww, polyorder_int, axis=0, mode="interp")

        if standardise:
            for j in range(out.shape[1]):
                col = out[:, j] - float(np.mean(out[:, j]))
                sd = float(np.std(col, ddof=0))
                if sd < 1e-12:
                    out[:, j] = 0.0
                else:
                    out[:, j] = col / sd

    return out[:, 0] if is_1d else out
