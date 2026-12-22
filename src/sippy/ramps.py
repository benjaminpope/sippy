"""Gap-anchored exponential ramps, segment offsets and per-segment splines, as bases for joint
periodogram fitting.

After a data gap (downlink, safe mode, sector boundary), space-telescope light curves often jump
and relax roughly exponentially over ~0.1--2 days. :func:`ramp_basis` builds, for each segment
between gaps, decaying exponential columns ``exp(-(t - t_start) / tau)`` and a step-offset
indicator, standardised with weights ``p = (1 / sigma^2) / sum(1 / sigma^2)``::

    column = (v - sum(p v)) / sqrt(sum(p (v - sum(p v))^2))     (fit_mean=True: centred)
    column = v / sqrt(sum(p v^2))                               (fit_mean=False: not centred)

Each column has prior variance ``Lambda = 1 / (l2 * sum(1 / sigma^2))``, in units of y^2
(``l2_exp`` for ramps, ``l2_offset`` for offsets): a ridge penalty scaled to the data precision.

Units: ``t``, ``gap`` and ``taus`` are in **days**, so the ``freqs`` you then pass to
:func:`sippy.periodogram` are in **cycles per day**. Typical use::

    ramp = sippy.ramp_basis(t_days, sigma)
    A, lam = sippy.combine_bases(basis.vectors, cbv_lambda, ramp)
    pg = sippy.periodogram(t_days, y, sigma, freqs_cpd, basis=A, Lambda=lam)

The ramps are then marginalised jointly with each test sinusoid rather than subtracted first.

:func:`spline_basis` builds the alternative for slow trends: cubic B-splines in each segment
between gaps, with flat priors, combined with other vectors in the same way.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline

from ._util import as_basis, as_sigma, as_times, check_positive, short_repr

__all__ = [
    "DWARF_TAUS",
    "GIANT_TAUS",
    "RampBasis",
    "split_segments",
    "ramp_basis",
    "SplineBasis",
    "spline_basis",
    "combine_bases",
]

DWARF_TAUS: tuple[float, ...] = (0.10, 0.30, 0.80, 2.00)   # days
GIANT_TAUS: tuple[float, ...] = (0.08, 0.25)               # days


@dataclass(frozen=True)
class RampBasis:
    """Result of :func:`ramp_basis`: standardised columns and their diagonal prior variances.

    Pass it to :func:`combine_bases`, or use ``vectors`` and ``Lambda`` directly as ``basis``
    and ``Lambda`` in :func:`sippy.periodogram`.
    """
    vectors: np.ndarray                     # (N, K) standardised columns
    Lambda: np.ndarray                      # (K,) prior variances, units of y**2, all finite
    labels: tuple[str, ...]                 # (K,) e.g. "exp:seg0:tau0.3", "offset:seg2"
    segments: tuple[tuple[int, int], ...]   # (start, stop) index pairs, stop exclusive

    __repr__ = short_repr


def split_segments(t, gap: float = 0.15, min_points: int = 1) -> list[tuple[int, int]]:
    """Index ranges of the runs of ``t`` between gaps.

    Parameters
    ----------
    t : array_like, shape (N,)
        Sorted times in days.
    gap : float, default 0.15
        A step longer than this (days) starts a new run.
    min_points : int, default 1
        Runs with fewer cadences are left out.

    Returns
    -------
    list of (int, int)
        ``(start, stop)`` index pairs, stop exclusive.

    Examples
    --------
    >>> sippy.split_segments(t_days)        # e.g. [(0, 9000), (9000, 17500)] for two orbits
    """
    t_arr = as_times(t, require_sorted=True)
    check_positive("gap", gap)
    if isinstance(min_points, bool) or int(min_points) != min_points or min_points < 1:
        raise ValueError("min_points must be an integer >= 1")
    if t_arr.size == 0:
        return []
    brk = np.r_[0, np.flatnonzero(np.diff(t_arr) > gap) + 1, t_arr.size]
    return [(int(a), int(b)) for a, b in zip(brk[:-1], brk[1:]) if b - a >= int(min_points)]


def _standardise(v, p, fit_mean):
    """``v`` centred on its weighted mean (only if ``fit_mean``) and scaled to weighted unit RMS;
    None if its RMS is below 1e-12 (nothing left to fit)."""
    vc = v - float(np.dot(p, v)) if fit_mean else v
    rms = float(np.sqrt(np.dot(p, vc * vc)))
    return None if rms < 1e-12 else vc / rms


def ramp_basis(
    t,
    sigma,
    *,
    gap: float = 0.15,
    taus: tuple[float, ...] = DWARF_TAUS,
    offsets: bool = True,
    l2_exp: float = 1e-3,
    l2_offset: float = 1e-6,
    fit_mean: bool = True,
    max_tau_fraction: float = 0.4,
    min_points: int = 10,
) -> RampBasis:
    """Gap-anchored ramp and segment-offset basis from times ``t`` (days) and ``sigma``.

    Parameters
    ----------
    t : array_like, shape (N,)
        Sorted times in days.
    sigma : float or array_like, shape (N,)
        Uncertainties, in the units of y.
    gap : float, default 0.15
        A step in ``t`` longer than this (days) starts a new segment.
    taus : tuple of float, default DWARF_TAUS
        E-folding times (days) of the ramps; ``DWARF_TAUS`` or ``GIANT_TAUS``.
    offsets : bool, default True
        Add a step-offset column per segment.
    l2_exp, l2_offset : float
        Ridge strengths of the ramp and offset columns (defaults 1e-3 and 1e-6); the prior
        variance is ``1 / (l2 * sum(1 / sigma^2))``.
    fit_mean : bool, default True
        Must equal the ``fit_mean`` you pass to :func:`sippy.periodogram`.
    max_tau_fraction : float, default 0.4
        A ramp is used only if ``tau <= max_tau_fraction * segment duration``.
    min_points : int, default 10
        Segments with fewer cadences get no columns.

    Returns
    -------
    RampBasis
        ``vectors`` (N, K), ``Lambda`` (K,), ``labels`` and ``segments``.

    Notes
    -----
    Each kept segment gets one exponential per allowed ``tau`` (zero outside the segment; none
    if the segment has zero duration), plus an offset column. With ``fit_mean=True`` the first
    segment's offset is left out (the fitted mean plays its part) and columns are centred; with
    ``fit_mean=False`` every segment has an offset, columns are not centred, and the offsets can
    represent a non-zero mean. Columns with weighted RMS below 1e-12 are dropped.

    Runs shorter than ``min_points`` cadences are dropped from ``RampBasis.segments``, so their
    cadences get no columns of their own and ``seg{i}`` labels index the kept segments only; with
    ``fit_mean=False`` such cadences are modelled at level zero.

    Examples
    --------
    >>> ramp = sippy.ramp_basis(t_days, sigma, taus=sippy.GIANT_TAUS)
    >>> ramp.labels
    """
    t_arr = as_times(t, require_sorted=True)
    sigma_arr = as_sigma(sigma, t_arr)
    taus_arr = np.asarray(taus, dtype=float)
    if taus_arr.ndim != 1 or taus_arr.size == 0 or not np.all(np.isfinite(taus_arr)) or np.any(taus_arr <= 0):
        raise ValueError("taus must be a non-empty 1-D sequence of finite positive values (days)")
    check_positive("l2_exp", l2_exp)
    check_positive("l2_offset", l2_offset)
    check_positive("max_tau_fraction", max_tau_fraction)

    segs = tuple(split_segments(t_arr, gap=gap, min_points=min_points))
    n = t_arr.size
    empty = RampBasis(vectors=np.zeros((n, 0), dtype=float), Lambda=np.zeros(0, dtype=float),
                      labels=(), segments=segs)
    if n == 0 or not segs:
        return empty

    w = 1.0 / (sigma_arr ** 2)
    w_sum = float(np.sum(w))
    p = w / w_sum                                     # normalised weights, sum to 1
    lam_exp = 1.0 / (float(l2_exp) * w_sum)
    lam_off = 1.0 / (float(l2_offset) * w_sum)

    cols: list[np.ndarray] = []
    lams: list[float] = []
    labels: list[str] = []

    def add(v, lam, label):
        col = _standardise(v, p, fit_mean)
        if col is not None:
            cols.append(col)
            lams.append(lam)
            labels.append(label)

    for si, (a, b) in enumerate(segs):
        ts = t_arr[a:b] - t_arr[a]                    # time since the segment started
        duration = float(ts[-1])
        if duration > 0.0:
            for tau in taus_arr:
                tau_f = float(tau)
                if tau_f > max_tau_fraction * duration:
                    continue                          # too slow to tell apart from an offset
                v = np.zeros(n, dtype=float)
                v[a:b] = np.exp(-ts / tau_f)
                add(v, lam_exp, f"exp:seg{si}:tau{tau_f:g}")
        if offsets and (not fit_mean or si > 0):
            v = np.zeros(n, dtype=float)
            v[a:b] = 1.0
            add(v, lam_off, f"offset:seg{si}")

    if not cols:
        return empty
    return RampBasis(
        vectors=np.column_stack(cols),
        Lambda=np.asarray(lams, dtype=float),
        labels=tuple(labels),
        segments=segs,
    )


class SplineBasis(RampBasis):
    """Result of :func:`spline_basis`. It has the fields of :class:`RampBasis`, so
    :func:`combine_bases` takes it in the same way; every ``Lambda`` entry is ``inf`` (flat)."""


def spline_basis(
    t,
    sigma,
    *,
    knot_hours: float = 6.0,
    gap: float = 0.15,
    fit_mean: bool = True,
) -> SplineBasis:
    """Cubic B-spline basis for slow trends, one spline per segment between gaps, flat priors.

    Parameters
    ----------
    t : array_like, shape (N,)
        Sorted times in days.
    sigma : float or array_like, shape (N,)
        Uncertainties, in the units of y. They set the weights used to scale and centre the
        columns, which has no effect on the periodogram because the priors are flat.
    knot_hours : float, default 6.0
        Largest knot spacing, in hours. Each segment is cut into the fewest equal intervals no
        longer than this.
    gap : float, default 0.15
        A step in ``t`` longer than this (days) starts a new segment.
    fit_mean : bool, default True
        Must equal the ``fit_mean`` you pass to :func:`sippy.periodogram`.

    Returns
    -------
    SplineBasis
        ``vectors`` (N, K), ``Lambda`` (K,) all ``inf``, ``labels`` and ``segments``.

    Raises
    ------
    ValueError
        If a segment is too short for its knots: fewer than 8 cadences, no time span, or more
        spline columns than half its cadences. Drop those cadences from ``t``, ``y``, ``sigma``
        and any other basis, or change ``gap`` or ``knot_hours``. Also if holes or repeated
        times inside a segment make its spline columns linearly dependent.

    Notes
    -----
    Columns are scaled to weighted unit RMS. The splines of a segment sum to one there, so with
    ``fit_mean=True`` the first column of the first segment is left out (the fitted mean plays
    its part) and the columns are centred on their weighted means, as in :func:`ramp_basis`;
    with ``fit_mean=False`` every column is kept, not centred, zero outside its segment, and the
    splines carry the mean.

    The splines absorb slow signal as well as slow trends. With the default ``knot_hours=6``, do
    not use this basis for stars that oscillate below about 60 micro-Hz; sensitivity below about
    25 micro-Hz is lost. Both limits move up in frequency in proportion as ``knot_hours`` is
    reduced.

    Examples
    --------
    >>> spline = sippy.spline_basis(t_days, sigma)
    >>> A, lam = sippy.combine_bases(cbv_vectors, None, spline)
    >>> pg = sippy.periodogram(t_days, y, sigma, freqs_cpd, basis=A, Lambda=lam)
    """
    t_arr = as_times(t, require_sorted=True)
    sigma_arr = as_sigma(sigma, t_arr)
    check_positive("knot_hours", knot_hours)

    segs = tuple(split_segments(t_arr, gap=gap))
    n = t_arr.size
    w = 1.0 / (sigma_arr ** 2)
    p = w / float(np.sum(w)) if n else w

    cols: list[np.ndarray] = []
    labels: list[str] = []
    for si, (a, b) in enumerate(segs):
        x = t_arr[a:b]
        duration = float(x[-1] - x[0])
        n_int = max(1, int(np.ceil(duration / (float(knot_hours) / 24.0))))
        n_col = n_int + 3                             # cubic: one column per interval, plus 3
        if b - a < 8 or duration <= 0.0 or n_col > (b - a) // 2:
            raise ValueError(
                f"segment {si} (cadences {a}:{b}, {b - a} points, {duration:.4g} d) is too short "
                f"for a cubic spline with knots every {knot_hours:g} h; drop those cadences from "
                "t, y, sigma and any other basis, or change gap or knot_hours"
            )
        knots = np.linspace(x[0], x[-1], n_int + 1)
        knots = np.r_[[knots[0]] * 3, knots, [knots[-1]] * 3]
        design = BSpline.design_matrix(x, knots, 3).toarray()
        block: dict[int, np.ndarray] = {}
        for j in range(n_col):
            v = np.zeros(n, dtype=float)
            v[a:b] = design[:, j]
            col = _standardise(v, p, fit_mean=False)  # None: no cadence under this spline
            if col is not None:
                block[j] = col
        # Holes or repeated times inside a segment can leave nonzero but dependent columns. The
        # fit factorises A^T C^-1 A, which squares the condition number, hence sqrt(eps).
        unit = np.column_stack(list(block.values()))[a:b] * np.sqrt(p[a:b])[:, None]
        s = np.linalg.svd(unit, compute_uv=False)
        if s[-1] <= s[0] * np.sqrt(np.finfo(float).eps):
            raise ValueError(
                f"segment {si} (cadences {a}:{b}) has holes or repeated times that leave its "
                f"splines with knots every {knot_hours:g} h linearly dependent; lower gap to "
                "split at the holes, drop the isolated cadences, or raise knot_hours"
            )
        for j, col in block.items():
            if fit_mean:
                if si == 0 and j == 0:
                    continue                          # the fitted mean plays its part
                col = _standardise(col, p, fit_mean)  # centred, as in ramp_basis
            if col is not None:
                cols.append(col)
                labels.append(f"spline:seg{si}:{j}")

    return SplineBasis(
        vectors=np.column_stack(cols) if cols else np.zeros((n, 0), dtype=float),
        Lambda=np.full(len(cols), np.inf),
        labels=tuple(labels),
        segments=segs,
    )


def combine_bases(basis, Lambda, ramp: RampBasis) -> tuple[np.ndarray, np.ndarray]:
    """Append a :class:`RampBasis` to an existing basis, for :func:`sippy.periodogram`.

    Parameters
    ----------
    basis : array_like, shape (N, K0), or None
        Existing basis on the same cadences, e.g. ``Basis.vectors`` or SPOC CBVs.
    Lambda : None or array_like, shape (K0,)
        Its prior: None for flat (``inf``) on all K0 columns, or variances in units of y^2. A
        (K0, K0) covariance raises ``NotImplementedError``.
    ramp : RampBasis
        From :func:`ramp_basis`.

    Returns
    -------
    A : numpy.ndarray, shape (N, K0 + K)
        Combined basis, the ramp columns last.
    lam : numpy.ndarray, shape (K0 + K,)
        Combined prior variances.

    Examples
    --------
    >>> A, lam = sippy.combine_bases(basis.vectors, None, sippy.ramp_basis(t_days, sigma))
    >>> pg = sippy.periodogram(t_days, y, sigma, freqs_cpd, basis=A, Lambda=lam)
    """
    if not isinstance(ramp, RampBasis):
        raise TypeError("ramp must be a RampBasis instance (from sippy.ramp_basis)")
    n = ramp.vectors.shape[0]

    if Lambda is not None:
        lam_arr = np.asarray(Lambda, dtype=float)
        if lam_arr.ndim == 2:
            raise NotImplementedError(
                "combine_bases only returns a 1-D diagonal prior variance vector; "
                "a 2-D (K0, K0) covariance Lambda is not supported"
            )
    else:
        lam_arr = None

    if basis is None:
        if lam_arr is not None:
            raise ValueError("Lambda must be None when basis is None")
        return ramp.vectors.copy(), ramp.Lambda.copy()

    b = as_basis(basis, n)
    k0 = b.shape[1]

    if lam_arr is None:
        lam0 = np.full(k0, np.inf, dtype=float)
    else:
        if lam_arr.shape != (k0,):
            raise ValueError(f"Lambda must have one entry per basis column, shape ({k0},), got {lam_arr.shape}")
        if np.any(np.isnan(lam_arr)) or np.any(lam_arr <= 0):
            raise ValueError("Lambda entries must be positive (or inf)")
        lam0 = lam_arr

    return np.hstack([b, ramp.vectors]), np.concatenate([lam0, ramp.Lambda])
