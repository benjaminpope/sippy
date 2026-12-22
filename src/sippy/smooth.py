"""Gap-aware Savitzky-Golay low-pass filter for nuisance basis vectors.

Co-trending vectors carry cadence-to-cadence noise of their own. On very bright stars with large
slow systematics, large fitted coefficients can inject that noise into the fit at every frequency.
`smooth_basis` replaces each column, within each gap-free segment, by a local least-squares
polynomial of order ``polyorder`` over a window of ``w`` cadences (scipy's ``savgol_filter`` with
``mode="interp"``):

```text
w = round(window_hours / 24 / dt), made odd, with dt the median positive step of t
```

so the smoothed vectors keep only variations slower than about the window (3 h: below roughly
90 micro-Hz). They then no longer model, or absorb, anything faster. Smoothing is opt-in and is not
uniformly better; see "Choosing a basis" in the documentation.

Units: ``t`` in days (as in `sippy.ramps`); ``window_hours`` in hours; ``gap`` in days.

Typical use:

```python
smooth = sippy.smooth_basis(t_days, cbv)            # same scale as cbv
pg = sippy.periodogram(t_days, y, sigma, freqs_cpd, basis=smooth, Lambda=lam)
```
"""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from ._util import as_basis, as_times, check_positive
from .ramps import split_segments

__all__ = ["smooth_basis"]


def _check_number(name: str, value) -> None:
    """Finite and > 0, and not a bool (``True`` would otherwise pass as 1)."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    check_positive(name, value)


def _window_cadences(t: np.ndarray, window_hours: float, polyorder: int) -> int:
    """Odd window length in cadences for ``window_hours`` at the median positive step of ``t``."""
    dt = np.diff(t)
    pos_dt = dt[dt > 0]
    if pos_dt.size == 0:
        raise ValueError("t must contain at least two distinct timestamps to determine cadence")
    window_cadences = float(window_hours) / 24.0 / float(np.median(pos_dt))
    if not np.isfinite(window_cadences):
        raise ValueError("window_hours is too large for the cadence of t")
    w = int(round(window_cadences))
    if w <= polyorder:
        raise ValueError(f"window_hours={window_hours} gives {w} cadences, "
                         f"which must exceed polyorder={polyorder}")
    return w + 1 if w % 2 == 0 else w


def _standardise_columns(out: np.ndarray) -> None:
    """In place: each column minus its mean, over its population std; ~constant columns -> 0."""
    for j in range(out.shape[1]):
        col = out[:, j] - float(np.mean(out[:, j]))
        sd = float(np.std(col, ddof=0))
        out[:, j] = 0.0 if sd < 1e-12 else col / sd


def smooth_basis(
    t,
    vectors,
    *,
    window_hours: float = 3.0,
    polyorder: int = 2,
    gap: float = 0.15,
    standardise: bool = False,
) -> np.ndarray:
    """Low-pass filter each basis column within each gap-free segment.

    Parameters
    ----------
    t : array_like, shape (N,)
        Times in days, sorted ascending and finite.
    vectors : array_like, shape (N, K) or (N,)
        Finite basis vector(s) to smooth, e.g. SPOC CBVs on the cadences of ``t``. Not modified.
    window_hours : float, default 3.0
        Window length in hours, converted to cadences with the median positive step of ``t``
        and made odd. It must come to more than ``polyorder`` cadences.
    polyorder : int, default 2
        Order of the local polynomial (`scipy.signal.savgol_filter`, ``mode="interp"``).
    gap : float, default 0.15
        Only steps longer than this (days) split the series into segments, as in
        `sippy.split_segments`; shorter gaps lie inside a segment and are filtered across
        as if the cadences were adjacent. A segment of ``polyorder`` cadences or fewer (after
        rounding down to an odd length) is left unchanged; a short one gets a shorter window.
    standardise : bool, default False
        False keeps the scale of the input, so prior variances ``Lambda`` fitted for the
        unsmoothed basis remain appropriate. True centres each column on its mean and divides by
        its population standard deviation (``ddof=0``; columns with standard deviation below
        1e-12 become zeros), so any ``Lambda`` must be refitted on the rescaled basis.

    Returns
    -------
    numpy.ndarray, same shape as vectors
        The smoothed vectors, float64, in the units of ``vectors`` (unless ``standardise``).

    Examples
    --------
    >>> smooth = sippy.smooth_basis(t_days, cbv, window_hours=3.0)
    >>> pg = sippy.periodogram(t_days, y, sigma, freqs_cpd, basis=smooth, Lambda=lam)
    """
    t = as_times(t, require_sorted=True)
    _check_number("gap", gap)
    _check_number("window_hours", window_hours)
    if isinstance(polyorder, bool) or not isinstance(polyorder, (int, np.integer)) or polyorder < 0:
        raise ValueError(f"polyorder must be an integer >= 0, got {polyorder!r}")
    polyorder = int(polyorder)

    is_1d = np.ndim(vectors) == 1
    out = as_basis(vectors, t.size, name="vectors").copy()
    if not np.all(np.isfinite(out)):
        raise ValueError(f"vectors has {np.count_nonzero(~np.isfinite(out))} non-finite values; "
                         "drop those cadences first (for SPOC CBVs, sippy.spoc.valid_cadences)")
    w = _window_cadences(t, window_hours, polyorder)

    if out.shape[1] > 0:
        for a, b in split_segments(t, gap=gap):
            n = b - a
            ww = min(w, n if n % 2 == 1 else n - 1)       # the window must fit in the segment
            if ww > polyorder:
                out[a:b] = savgol_filter(out[a:b], ww, polyorder, axis=0, mode="interp")
        if standardise:
            _standardise_columns(out)
    return out[:, 0] if is_1d else out
