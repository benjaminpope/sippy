"""Small helpers shared by the sippy modules: input checks with readable messages, a robust
scatter estimate, and a short ``repr`` for the result dataclasses. Nothing here is public."""
from __future__ import annotations

import dataclasses

import numpy as np

MAD_TO_SIGMA = 1.4826   # median absolute deviation -> Gaussian standard deviation


# ----------------------------------------------------------------------------- input checks
def as_times(t, *, require_sorted: bool = False) -> np.ndarray:
    """``t`` as a finite 1-D float array (optionally also sorted ascending)."""
    t = np.asarray(t, dtype=float)
    if t.ndim != 1:
        raise ValueError(f"t must be a 1-D array of times, got shape {t.shape}")
    if not np.all(np.isfinite(t)):
        raise ValueError(f"t has {np.count_nonzero(~np.isfinite(t))} non-finite values; "
                         "drop those cadences first")
    if require_sorted and t.size > 1 and np.any(np.diff(t) < 0):
        raise ValueError("t must be sorted ascending (use np.argsort(t) to reorder t, y and sigma)")
    return t


def as_sigma(sigma, t: np.ndarray) -> np.ndarray:
    """``sigma`` (a scalar or one value per cadence) as an array of shape ``t.shape``, all > 0."""
    s = np.asarray(sigma, dtype=float)
    if s.ndim != 0 and s.shape != t.shape:
        raise ValueError(f"sigma must be a scalar or have one entry per cadence (shape {t.shape}), "
                         f"got shape {s.shape}")
    if not (np.all(np.isfinite(s)) and np.all(s > 0)):
        raise ValueError("sigma must be finite and positive (a zero or NaN uncertainty usually "
                         "marks a bad cadence: drop it)")
    return np.broadcast_to(s, t.shape)


def as_series(name: str, y, n: int) -> np.ndarray:
    """A finite 1-D float array of length ``n`` (one value per cadence)."""
    y = np.asarray(y, dtype=float)
    if y.shape != (n,):
        raise ValueError(f"{name} must have one value per cadence (shape ({n},)), got shape {y.shape}")
    if not np.all(np.isfinite(y)):
        raise ValueError(f"{name} has {np.count_nonzero(~np.isfinite(y))} non-finite values; "
                         "drop those cadences first")
    return y


def as_basis(basis, n: int, name: str = "basis") -> np.ndarray:
    """``basis`` as an (n, K) float array; a 1-D array is one column."""
    b = np.asarray(basis, dtype=float)
    if b.ndim == 1:
        b = b[:, None]
    if b.ndim != 2 or b.shape[0] != n:
        raise ValueError(f"{name} must have shape ({n}, K), one row per cadence, got shape {b.shape}")
    return b


def check_positive(name: str, value) -> None:
    """Raise unless ``value`` is a finite number > 0."""
    if not (np.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be finite and positive, got {value!r}")


# ----------------------------------------------------------------------------- statistics
def robust_sigma(x) -> float:
    """Robust standard deviation of the finite entries of ``x`` (scaled MAD); NaN if none."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(MAD_TO_SIGMA * np.median(np.abs(x - np.median(x)))) if x.size else np.nan


# ----------------------------------------------------------------------------- printing
def _describe(value) -> str:
    if isinstance(value, np.ndarray):
        return f"array(shape={value.shape}, dtype={value.dtype})"
    if isinstance(value, dict):
        return f"dict(keys={list(value)})"
    if isinstance(value, (list, tuple)) and len(value) > 6:
        return f"{type(value).__name__}(len={len(value)})"
    return repr(value)


def short_repr(self) -> str:
    """``repr`` for a result dataclass that shows array shapes instead of every value."""
    parts = [f"{f.name}={_describe(getattr(self, f.name))}" for f in dataclasses.fields(self)]
    return f"{type(self).__name__}({', '.join(parts)})"
