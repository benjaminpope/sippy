"""Deterministic gap-anchored exponential ramp and segment-offset basis for joint periodogram fitting.

After a data gap (downlink, safe mode, sector boundary), space-telescope light curves often jump
and relax roughly exponentially over ~0.1--2 days. :func:`ramp_basis` builds decaying exponential
columns anchored at the start of each segment and one step-offset indicator per segment, centred on
their inverse-variance weighted mean when ``fit_mean=True`` and left uncentred when
``fit_mean=False``, scaled to inverse-variance weighted unit RMS, and paired with prior variances
``Lambda`` scaled to the data precision ``sum(1 / sigma**2)``.

Time ``t`` is in **days** throughout this module; ``freqs`` passed to :func:`sippy.periodogram` must
therefore be in **cycles per day** (or the caller converts ``freqs`` / ``t`` consistently outside
this module). Pass ``basis`` and ``Lambda`` directly (or combined with an ensemble/CBV basis via
:func:`combine_bases`) into :func:`sippy.periodogram` so the ramps are marginalised jointly with
each test sinusoid rather than subtracted beforehand.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "DWARF_TAUS",
    "GIANT_TAUS",
    "RampBasis",
    "split_segments",
    "ramp_basis",
    "combine_bases",
]

DWARF_TAUS: tuple[float, ...] = (0.10, 0.30, 0.80, 2.00)   # days
GIANT_TAUS: tuple[float, ...] = (0.08, 0.25)               # days


@dataclass(frozen=True)
class RampBasis:
    """Standardised gap-anchored ramp columns and matching diagonal prior variances."""
    vectors: np.ndarray                     # (N, K) standardised columns
    Lambda: np.ndarray                      # (K,) prior variances, units of y**2, all finite
    labels: tuple[str, ...]                 # e.g. "exp:seg0:tau0.3", "offset:seg2"
    segments: tuple[tuple[int, int], ...]   # (start, stop) index pairs, stop exclusive


def _validate_t(t) -> np.ndarray:
    t_arr = np.asarray(t, dtype=float)
    if t_arr.ndim != 1:
        raise ValueError("t must be a 1-D array")
    if not np.all(np.isfinite(t_arr)):
        raise ValueError("t must be finite")
    if t_arr.size > 1 and np.any(np.diff(t_arr) < 0):
        raise ValueError("t must be sorted ascending")
    return t_arr


def split_segments(t, gap: float = 0.15, min_points: int = 1) -> list[tuple[int, int]]:
    """Index ranges of runs of ``t`` (sorted, days) separated by gaps longer than ``gap`` days."""
    t_arr = _validate_t(t)
    if not np.isfinite(gap) or gap <= 0:
        raise ValueError("gap must be finite and positive")
    if isinstance(min_points, bool) or int(min_points) != min_points or min_points < 1:
        raise ValueError("min_points must be an integer >= 1")
    if t_arr.size == 0:
        return []
    min_pts = int(min_points)
    brk = np.r_[0, np.flatnonzero(np.diff(t_arr) > gap) + 1, t_arr.size]
    return [(int(a), int(b)) for a, b in zip(brk[:-1], brk[1:]) if b - a >= min_pts]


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
    """Build a gap-anchored ramp and segment-offset basis from timestamps ``t`` (days) and ``sigma``.

    Each segment with at least ``min_points`` cadences receives an exponential ``exp(-(t - t_start)/tau)``
    (evaluated on that segment's slice only, zero elsewhere; skipped if the segment has zero duration)
    for every ``tau`` in ``taus`` satisfying ``tau <= max_tau_fraction * duration``, plus an optional
    indicator column (omitted on the first segment when ``fit_mean=True``, emitted on all segments
    when ``fit_mean=False``). The ``fit_mean`` passed to :func:`ramp_basis` must equal the ``fit_mean``
    passed to :func:`sippy.periodogram`.

    Columns are centred on their weighted mean (weights ``1 / sigma**2``) only when ``fit_mean=True``;
    when ``fit_mean=False`` they are not centred and are scaled by the weighted RMS of the uncentred
    column (columns with weighted RMS below ``1e-12`` are dropped). Thus with ``fit_mean=False`` a
    single segment keeps its ``offset:seg0`` column, ``M`` segments give ``M`` offset columns of full
    column rank, and the basis can represent a non-zero mean. Surviving columns are assigned prior
    variance ``1 / (l2 * sum(1 / sigma**2))``.

    Runs shorter than ``min_points`` cadences are dropped from ``RampBasis.segments``, so their
    cadences get no columns of their own and ``seg{i}`` labels index the kept segments only; with
    ``fit_mean=False`` such cadences are modelled at level zero.
    """
    t_arr = _validate_t(t)
    sigma_raw = np.asarray(sigma, dtype=float)
    if sigma_raw.ndim == 0:
        if not (np.isfinite(sigma_raw) and sigma_raw > 0):
            raise ValueError("sigma must be finite and positive")
        sigma_arr = np.broadcast_to(sigma_raw, t_arr.shape)
    elif sigma_raw.ndim == 1 and sigma_raw.shape == t_arr.shape:
        if not (np.all(np.isfinite(sigma_raw)) and np.all(sigma_raw > 0)):
            raise ValueError("sigma must be finite and positive")
        sigma_arr = sigma_raw
    else:
        raise ValueError("sigma must be a positive finite scalar or a 1-D array matching t")

    taus_arr = np.asarray(taus, dtype=float)
    if taus_arr.ndim != 1 or taus_arr.size == 0 or not np.all(np.isfinite(taus_arr)) or np.any(taus_arr <= 0):
        raise ValueError("taus must be a non-empty 1-D sequence of finite positive values")
    if not np.isfinite(l2_exp) or l2_exp <= 0:
        raise ValueError("l2_exp must be finite and positive")
    if not np.isfinite(l2_offset) or l2_offset <= 0:
        raise ValueError("l2_offset must be finite and positive")
    if not np.isfinite(max_tau_fraction) or max_tau_fraction <= 0:
        raise ValueError("max_tau_fraction must be finite and positive")

    segs = tuple(split_segments(t_arr, gap=gap, min_points=min_points))
    n = t_arr.size
    if n == 0 or not segs:
        return RampBasis(
            vectors=np.zeros((n, 0), dtype=float),
            Lambda=np.zeros(0, dtype=float),
            labels=(),
            segments=segs,
        )

    w = 1.0 / (sigma_arr ** 2)
    w_sum = float(np.sum(w))
    p = w / w_sum
    lam_exp = 1.0 / (float(l2_exp) * w_sum)
    lam_off = 1.0 / (float(l2_offset) * w_sum)

    cols: list[np.ndarray] = []
    lams: list[float] = []
    labels: list[str] = []

    for si, (a, b) in enumerate(segs):
        ts = t_arr[a:b] - t_arr[a]
        duration = float(ts[-1])
        if duration > 0.0:
            for tau in taus_arr:
                tau_f = float(tau)
                if tau_f > max_tau_fraction * duration:
                    continue
                v = np.zeros(n, dtype=float)
                v[a:b] = np.exp(-ts / tau_f)
                vc = v - float(np.dot(p, v)) if fit_mean else v
                rms = float(np.sqrt(np.dot(p, vc * vc)))
                if rms < 1e-12:
                    continue
                cols.append(vc / rms)
                lams.append(lam_exp)
                labels.append(f"exp:seg{si}:tau{tau_f:g}")
        if offsets and (not fit_mean or si > 0):
            v = np.zeros(n, dtype=float)
            v[a:b] = 1.0
            vc = v - float(np.dot(p, v)) if fit_mean else v
            rms = float(np.sqrt(np.dot(p, vc * vc)))
            if rms < 1e-12:
                continue
            cols.append(vc / rms)
            lams.append(lam_off)
            labels.append(f"offset:seg{si}")

    if not cols:
        return RampBasis(
            vectors=np.zeros((n, 0), dtype=float),
            Lambda=np.zeros(0, dtype=float),
            labels=(),
            segments=segs,
        )
    return RampBasis(
        vectors=np.column_stack(cols),
        Lambda=np.asarray(lams, dtype=float),
        labels=tuple(labels),
        segments=segs,
    )


def combine_bases(basis, Lambda, ramp: RampBasis) -> tuple[np.ndarray, np.ndarray]:
    """Stack an existing basis ``(N, K0)`` with flat or given priors and a :class:`RampBasis`.

    ``basis`` may be ``None``. ``Lambda`` ``None`` means flat (``inf``) for the ``K0`` columns; a
    ``(K0,)`` vector is kept. Returns ``(A, lam)`` with ``A`` of shape ``(N, K0 + K)`` and ``lam``
    a ``(K0 + K,)`` variance vector. A ``(K0, K0)`` covariance ``Lambda`` raises
    ``NotImplementedError`` with a clear message.
    """
    if not isinstance(ramp, RampBasis):
        raise TypeError("ramp must be a RampBasis instance")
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

    b = np.asarray(basis, dtype=float)
    if b.ndim == 1:
        b = b[:, None]
    if b.ndim != 2 or b.shape[0] != n:
        raise ValueError(f"basis must have shape ({n}, K0), got {b.shape}")
    k0 = b.shape[1]

    if lam_arr is None:
        lam0 = np.full(k0, np.inf, dtype=float)
    else:
        if lam_arr.ndim != 1 or lam_arr.shape != (k0,):
            raise ValueError(f"Lambda must have shape ({k0},), got {lam_arr.shape}")
        if np.any(np.isnan(lam_arr)) or np.any(lam_arr <= 0):
            raise ValueError("Lambda entries must be positive (or inf)")
        lam0 = lam_arr

    return np.hstack([b, ramp.vectors]), np.concatenate([lam0, ramp.Lambda])
