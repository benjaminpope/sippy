"""Basis-builder input from k2sc outputs (k2sc is NOT a dependency; it is imported lazily).

Entry point: :func:`build_basis_from_k2sc`. It takes one :class:`K2scStar` per ensemble star
(time, flux, the k2sc position component, the k2sc time-trend component, quality), aligns the
stars by cadence number, forms an (n_star, n_cad) relative-flux matrix and calls
:func:`sippy.build_basis`. The ``input`` argument chooses what the matrix holds:

* ``"k2sc_corrected"`` (default): flux minus the position component (its median removed), so the
  time trend and everything else are kept. This is the default because on the one field tested
  (see the README) it gave the best held-out residual at 85 and 1000 muHz (third at 1 d, behind the
  time trend and SPOC single-scale CBVs).
* ``"k2sc_trend"``: the k2sc time-trend component alone (offered for slow trends).
* ``"raw"``: the SAP flux as given; no k2sc component is used.

k2sc v2 (branch ``v2-dev``) needs about 17 GB and a minute per star, so :func:`run_k2sc` is never
run in CI. The k2sc call itself is untested here; everything downstream of its outputs is tested
with synthetic components. k2sc should be given the TESS ``POS_CORR1`` / ``POS_CORR2`` columns as
its position inputs ``x``, ``y`` (not per-star centroids).

Missing data follow the rest of the package (see ``build_basis``): a cadence whose flux or needed
component is non-finite, or whose quality flag is non-zero, is missing for that star only (NaN in
the matrix, weight zero in the fit). A star is never dropped silently; ``frac_valid`` reports the
fraction of grid cadences each star has, for the caller (or ``screen_variables``) to act on.
The one exception is a star with no valid cadence at all, which raises ``ValueError`` (``build_basis``
cannot fit an all-missing row). A cadence also needs a finite ``time``. Grid cadences where no star
has valid data are NaN in ``K2scBasis.vectors`` (as :func:`sippy.load_spoc_cbvs` does for gaps), so
``valid_cadences`` drops them. The median of each star's valid flux must be positive (the flux is
normalised by it).

k2sc reports whether its GP fit converged (``success``); this is recorded on the star and as
``K2scBasis.converged``, and :func:`build_basis_from_k2sc` warns about unconverged stars but does not
exclude them: that choice is the caller's.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from ._util import short_repr
from .basis import Basis, build_basis

__all__ = ["K2scStar", "K2scBasis", "INPUTS", "k2sc_available", "relative_flux", "run_k2sc",
           "k2sc_relative_flux", "ensemble_matrix", "build_basis_from_k2sc"]

INPUTS = ("k2sc_corrected", "k2sc_trend", "raw")
_KIND_TO_INPUT = {"position_corrected": "k2sc_corrected", "time_trend": "k2sc_trend", "sap": "raw"}


@dataclass
class K2scStar:
    """Per-star k2sc outputs, all of length n_cad_star (one entry per cadence the star has).

    ``position`` and ``time_trend`` are k2sc's ``tr_position`` and ``tr_time`` (flux units, same as
    ``flux``); either may be ``None`` if the chosen ``input`` does not need it. ``quality`` is 0 for
    good cadences (``None``: all good). ``cadenceno`` aligns stars that dropped different cadences.
    """
    cadenceno: np.ndarray
    time: np.ndarray
    flux: np.ndarray
    position: np.ndarray | None = None
    time_trend: np.ndarray | None = None
    quality: np.ndarray | None = None
    success: bool = True          # k2sc's GP-fit convergence flag (``res.success``)

    __repr__ = short_repr

    def __post_init__(self):
        self.cadenceno = np.asarray(self.cadenceno)
        n = self.cadenceno.shape
        if self.cadenceno.ndim != 1:
            raise ValueError("cadenceno must be 1-D")
        if not np.all(np.isfinite(self.cadenceno)):
            raise ValueError("cadenceno must be finite")
        if np.unique(self.cadenceno).size != self.cadenceno.size:
            raise ValueError("cadenceno contains duplicates")
        for name in ("time", "flux", "position", "time_trend", "quality"):
            a = getattr(self, name)
            if a is not None:
                a = np.asarray(a)
                if a.shape != n:
                    raise ValueError(f"{name} must have the same shape as cadenceno")
                setattr(self, name, a)


@dataclass
class K2scBasis:
    """A :class:`sippy.Basis` plus the cadence grid it lives on and the ensemble bookkeeping."""
    basis: Basis
    cadenceno: np.ndarray     # (n_cad,) grid the vectors are defined on
    time: np.ndarray          # (n_cad,) median time over the stars that have each cadence (NaN if none)
    matrix: np.ndarray        # (n_star, n_cad) relative flux that was decomposed (NaN = missing)
    frac_valid: np.ndarray    # (n_star,) fraction of grid cadences present for each star
    input: str
    converged: np.ndarray     # (n_star,) k2sc GP fit converged (always True for stars not from k2sc)

    __repr__ = short_repr

    @property
    def vectors(self) -> np.ndarray:
        return self.basis.vectors


def k2sc_available() -> bool:
    try:
        import k2sc  # noqa: F401
    except ImportError:
        return False
    return True


def relative_flux(component, sap, valid) -> np.ndarray:
    """``component / median(sap)`` minus its median, over ``valid`` cadences; NaN elsewhere.

    The median of ``sap`` over ``valid`` must be positive (it is the normalisation)."""
    component, sap, valid = (np.asarray(a) for a in (component, sap, valid))
    base = np.median(sap[valid])
    if not base > 0:
        raise ValueError(f"median flux over valid cadences must be positive, got {base:g}")
    r = component / base
    out = r - np.median(r[valid])
    return np.where(valid, out, np.nan)


def _check_input(input):
    if input not in INPUTS:
        raise ValueError(f"input must be one of {INPUTS}, got {input!r}")
    return input


def _star_relative_flux(star: K2scStar, input: str) -> np.ndarray:
    """Relative flux (n_cad_star,) of one star for the chosen input; NaN at missing cadences."""
    flux = np.asarray(star.flux, float)
    valid = np.isfinite(flux) & np.isfinite(np.asarray(star.time, float))
    if star.quality is not None:
        valid &= np.asarray(star.quality) == 0
    if input == "raw":
        comp = flux
    elif input == "k2sc_trend":
        if star.time_trend is None:
            raise ValueError("input='k2sc_trend' needs time_trend on every star")
        comp = np.asarray(star.time_trend, float)
        valid &= np.isfinite(comp)
    else:
        if star.position is None:
            raise ValueError("input='k2sc_corrected' needs position on every star")
        pos = np.asarray(star.position, float)
        valid &= np.isfinite(pos)
        if not valid.any():
            return np.full(flux.shape, np.nan)
        comp = flux - (pos - np.median(pos[valid]))
    if not valid.any():
        return np.full(flux.shape, np.nan)
    return relative_flux(comp, flux, valid)


def ensemble_matrix(stars, input="k2sc_corrected", cadenceno=None):
    """Align stars by cadence number and stack their relative flux.

    Returns ``(matrix, cadenceno, time)``. The grid is the sorted union of the stars' cadence
    numbers unless ``cadenceno`` is given (cadences of a star outside it are ignored). Cadences a
    star lacks (or with non-finite flux, component, time, or quality != 0) are NaN for that star.
    ``time`` is the median over stars of the finite times present, NaN where no star has one.
    """
    _check_input(input)
    stars = list(stars)
    if not stars:
        raise ValueError("need at least one star")
    grid = (np.unique(np.concatenate([s.cadenceno for s in stars])) if cadenceno is None
            else np.asarray(cadenceno))
    if grid.ndim != 1 or grid.size == 0 or not np.all(np.isfinite(grid)) or np.any(np.diff(grid) <= 0):
        raise ValueError("cadenceno grid must be a non-empty, finite, strictly increasing 1-D array")
    mat = np.full((len(stars), grid.size), np.nan)
    times = np.full((len(stars), grid.size), np.nan)
    for i, s in enumerate(stars):
        rel = _star_relative_flux(s, input)
        pos = np.searchsorted(grid, s.cadenceno)
        inside = (pos < grid.size) & (grid[np.minimum(pos, grid.size - 1)] == s.cadenceno)
        mat[i, pos[inside]] = rel[inside]
        times[i, pos[inside]] = np.asarray(s.time, float)[inside]
    have = np.isfinite(times)
    t = np.full(grid.size, np.nan)
    for j in np.flatnonzero(have.any(0)):
        t[j] = np.median(times[have[:, j], j])
    return mat, grid, t


def build_basis_from_k2sc(stars, k=8, input="k2sc_corrected", cadenceno=None, **kwargs) -> K2scBasis:
    """Build the common-mode basis from per-star k2sc outputs; ``input`` as in the module docstring.

    ``kwargs`` go to :func:`sippy.build_basis` (``n_iter``, ``delta``). A star with some non-finite
    cadences stays in the ensemble with those cadences missing; ``frac_valid`` tells you how many. A
    star with none raises ``ValueError``. Grid cadences with no valid star are NaN in ``vectors``;
    stars whose k2sc fit did not converge (``K2scStar.success``) trigger a warning, nothing more.
    """
    stars = list(stars)
    mat, grid, t = ensemble_matrix(stars, input, cadenceno)
    empty = np.flatnonzero(~np.isfinite(mat).any(axis=1))
    if empty.size:   # build_basis itself fails (SVD) on an all-missing row, so say which stars
        raise ValueError(f"stars {empty.tolist()} have no valid cadence for input={input!r}; remove them")
    converged = np.array([bool(s.success) for s in stars])
    if not converged.all():
        warnings.warn(f"k2sc GP fit did not converge for stars {np.flatnonzero(~converged).tolist()}; "
                      "they are kept in the ensemble (drop them from `stars` to exclude)", stacklevel=2)
    basis = build_basis(mat, None, k=k, **kwargs)
    basis.vectors[~np.isfinite(mat).any(axis=0)] = np.nan   # unsupported cadences, as load_spoc_cbvs
    return K2scBasis(basis, grid, t, mat, np.isfinite(mat).mean(axis=1), input, converged)


def run_k2sc(time, flux, x, y, quality=None, cadenceno=None, **kwargs) -> K2scStar:
    """Run k2sc (v2) on one star and return its components as a :class:`K2scStar`.

    ``x``, ``y`` should be TESS ``POS_CORR1``, ``POS_CORR2``. Needs ~17 GB and ~1 min per star.
    Raises ``ImportError`` with an explanation if k2sc is not installed.
    """
    try:
        from k2sc.pipeline import detrend_array   # not exported by the k2sc package namespace
    except ImportError as exc:
        raise ImportError("k2sc is not installed. It is an optional dependency (branch v2-dev of k2sc, "
                          "about 17 GB per star) needed only by run_k2sc; build_basis_from_k2sc works "
                          "on precomputed K2scStar components without it") from exc
    time, flux = np.asarray(time, float), np.asarray(flux, float)
    quality = np.zeros(time.shape, int) if quality is None else np.asarray(quality)
    res = detrend_array(time, flux, x=x, y=y, quality=quality, mission="TESS", splits="auto", **kwargs)
    cad = np.arange(time.size) if cadenceno is None else cadenceno
    return K2scStar(cad, time, flux, np.asarray(res.tr_position, float), np.asarray(res.tr_time, float), quality,
                    bool(res.success))


def k2sc_relative_flux(time, flux, x, y, quality, kind="position_corrected", **kwargs) -> np.ndarray:
    """One star's chosen component as relative flux (n_cad,); ``kind`` is ``'sap'``, ``'time_trend'``
    or ``'position_corrected'`` (the older names of ``'raw'``, ``'k2sc_trend'``, ``'k2sc_corrected'``).
    Prefer :func:`build_basis_from_k2sc`, which also aligns cadences."""
    if kind not in _KIND_TO_INPUT:
        raise ValueError("kind must be 'sap', 'time_trend' or 'position_corrected'")
    input = _KIND_TO_INPUT[kind]
    if input == "raw":
        star = K2scStar(np.arange(len(flux)), time, flux, quality=quality)
    else:
        star = run_k2sc(time, flux, x, y, quality, **kwargs)
    return _star_relative_flux(star, input)
