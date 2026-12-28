"""Read TESS SPOC cotrending basis vector (CBV) FITS files onto a cadence grid.

Ported from ``halophot.cbv.load_tess_spoc_cbvs`` (halophot, branch ``dev``). Extensions are
SingleScale, MultiScale (one per band) and Spike. Only the reader is kept here.
"""
from __future__ import annotations

import contextlib
import os
import re
import warnings
from typing import Any, Sequence

import numpy as np
from astropy.io import fits

__all__ = ["load_spoc_cbvs", "valid_cadences"]


def _norm_label(text: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def _find_cbv_hdus(hdul: fits.HDUList, cbv_type: str) -> list:
    """All binary tables whose ``CBV_TYPE`` (or an ``EXTNAME`` segment) matches ``cbv_type``
    (MultiScale has one extension per band; all are returned, in file order)."""
    want = _norm_label(cbv_type)
    out = []
    for hdu in hdul:
        ctype = hdu.header.get("CBV_TYPE")
        labels = {ctype} if ctype is not None else set(str(hdu.name).split("."))
        if isinstance(hdu, fits.BinTableHDU) and want in {_norm_label(lab) for lab in labels}:
            out.append(hdu)
    if not out:
        raise ValueError(f"No CBV extension with CBV_TYPE matching {cbv_type!r} was found.")
    return out


def _align_columns(native: np.ndarray, src_key: np.ndarray, dst_key: np.ndarray, tol: float) -> np.ndarray:
    """Map ``native[:, j]`` (keyed by ``src_key``) onto ``dst_key``, ``NaN`` where unmatched."""
    out = np.full((native.shape[0], dst_key.size), np.nan, dtype=np.float64)
    fin = np.flatnonzero(np.isfinite(src_key))
    if fin.size == 0:
        return out
    order = fin[np.argsort(src_key[fin], kind="stable")]
    sorted_key = src_key[order]
    pos = np.searchsorted(sorted_key, dst_key)
    right = np.clip(pos, 0, sorted_key.size - 1)
    left = np.clip(pos - 1, 0, sorted_key.size - 1)
    use_left = np.abs(dst_key - sorted_key[left]) <= np.abs(sorted_key[right] - dst_key)
    nearest = np.where(use_left, left, right)
    with np.errstate(invalid="ignore"):
        ok = np.abs(sorted_key[nearest] - dst_key) <= tol
    out[:, ok] = native[:, order[nearest[ok]]]
    return out


def _interp_columns(native: np.ndarray, src_time: np.ndarray, dst_time: np.ndarray) -> np.ndarray:
    """Linearly interpolate each finite CBV row onto ``dst_time`` across steps <= 1.5 cadences."""
    out = np.full((native.shape[0], dst_time.size), np.nan, dtype=np.float64)
    t_fin = np.sort(src_time[np.isfinite(src_time)])
    steps = np.diff(t_fin)
    if not np.any(steps > 0.0):
        return out
    max_step = 1.5 * float(np.median(steps[steps > 0.0]))
    for k, row in enumerate(native):
        ok = np.isfinite(src_time) & np.isfinite(row)
        if np.sum(ok) < 2:
            continue
        order = np.argsort(src_time[ok], kind="stable")
        ts, vs = src_time[ok][order], row[ok][order]
        right = np.clip(np.searchsorted(ts, dst_time, side="right"), 1, ts.size - 1)
        left = right - 1
        with np.errstate(invalid="ignore"):
            exact = (dst_time == ts[left]) | (dst_time == ts[right])
            short = (ts[right] - ts[left] <= max_step) | exact
            inside = (dst_time >= ts[left]) & (dst_time <= ts[right]) & short
        frac = (dst_time[inside] - ts[left[inside]]) / (ts[right[inside]] - ts[left[inside]])
        out[k, inside] = vs[left[inside]] + frac * (vs[right[inside]] - vs[left[inside]])
    return out


def _read_native(hdu, n_components: int):
    data = hdu.data
    names = {c.upper(): c for c in data.columns.names}
    k_eff = 0
    while k_eff < int(n_components) and f"VECTOR_{k_eff + 1}" in names:
        k_eff += 1
    if k_eff < 1:
        raise ValueError("CBV extension has no VECTOR_1 column (or n_components < 1).")
    native = np.vstack([np.asarray(data[names[f"VECTOR_{k}"]], dtype=np.float64) for k in range(1, k_eff + 1)])
    if "GAP" in names:
        native[:, np.asarray(data[names["GAP"]]).astype(bool)] = np.nan
    keys = {k: np.asarray(data[names[k]], dtype=np.float64) for k in ("CADENCENO", "TIME") if k in names}
    return native, keys


def load_spoc_cbvs(
    cbv_fits: str | os.PathLike[str] | fits.HDUList,
    *,
    cadenceno: np.ndarray | None = None,
    time_btjd: np.ndarray | None = None,
    n_components: int = 8,
    cbv_types: str | Sequence[str] = "SingleScale",
) -> np.ndarray:
    """Read CBVs from a TESS SPOC ``*-cbv.fits`` file as an ``(n_cad, K)`` basis matrix.

    Parameters
    ----------
    cbv_fits : str, path or astropy.io.fits.HDUList
        The CBV file.
    cadenceno : array_like of int, shape (n_cad,), optional
        Cadence numbers of the light curve; matched exactly. This is the way to match (see Notes).
    time_btjd : array_like, shape (n_cad,), optional
        **Spacecraft** times in days, not the light curve's ``TIME``, despite the name: pass its
        ``TIME - TIMECORR``. Without ``cadenceno``, matched to the nearest CBV ``TIME`` within half a cadence; if
        ``cadenceno`` matches nothing, vectors are interpolated linearly onto ``time_btjd``
        across steps of at most 1.5 cadences.
    n_components : int, default 8
        Vectors taken from each matching extension (from all bands for MultiScale).
    cbv_types : str or sequence of str, default "SingleScale"
        ``"SingleScale"``, ``"MultiScale"`` and/or ``"Spike"``; columns of all matches are
        stacked in the order given.

    Returns
    -------
    numpy.ndarray, shape (n_cad, K)
        The basis. Unmatched or gapped cadences are ``NaN``: drop them (see
        `valid_cadences`) before building a periodogram. With neither ``cadenceno`` nor
        ``time_btjd``, the native ``(n_cbv, K)`` vectors.

    Warns
    -----
    UserWarning
        If given ``time_btjd`` but no ``cadenceno`` and the file has a ``CADENCENO`` column.

    Notes
    -----
    The two files use different clocks. The ``TIME`` of a SPOC light curve is corrected to the
    solar-system barycentre; the ``TIME`` of a CBV file is time on the spacecraft (although its
    header may say ``TIMEREF = SOLARSYSTEM``). They differ by the light travel time between the
    spacecraft and the barycentre, up to about 500 s, which changes with the star and the
    sector. So matching a light curve's ``TIME`` to the file's can silently take rows several
    2-minute cadences away. For 2-minute data, cadence numbers are the same in both files.

    When the cadence numbers are not in the CBV file (such as 20-second data), the
    interpolation needs spacecraft times: the light curve's ``TIME - TIMECORR``. With
    lightkurve, ``time_btjd=lc.time.value - lc.timecorr.value``.

    Examples
    --------
    >>> from sippy.spoc import valid_cadences
    >>> cbv = sippy.load_spoc_cbvs("tess...-cbv.fits", cadenceno=lc_cadenceno)
    >>> ok = valid_cadences(cbv, flux)
    >>> pg = sippy.periodogram(t[ok], flux[ok], err[ok], freqs_cpd, basis=cbv[ok])
    """
    types = [cbv_types] if isinstance(cbv_types, str) else list(cbv_types)
    is_hdul = isinstance(cbv_fits, fits.HDUList)
    blocks, by_time_only = [], False
    with contextlib.nullcontext(cbv_fits) if is_hdul else fits.open(cbv_fits, memmap=False) as hdul:
        for ty in types:
            for hdu in _find_cbv_hdus(hdul, ty):
                native, keys = _read_native(hdu, n_components)
                by_time_only |= cadenceno is None and time_btjd is not None and "CADENCENO" in keys
                blocks.append(_place_on_grid(native, keys, cadenceno, time_btjd))
    if by_time_only:
        warnings.warn(
            "load_spoc_cbvs is matching by time_btjd alone. The CBV file's TIME is spacecraft time, "
            "but a light curve's TIME is corrected to the solar-system barycentre (up to about 500 s "
            "away), so this can silently take the wrong rows. Pass cadenceno= (the light curve's "
            "cadence numbers) instead. If those are not in the file (such as 20-second data), also "
            "pass spacecraft times, TIME - TIMECORR, as time_btjd.",
            UserWarning, stacklevel=2)
    return np.vstack(blocks).T


def _place_on_grid(native, keys, cadenceno, time_btjd):
    """Put the (n_vec, n_cbv_cad) vectors of one extension on the caller's cadences, as
    `load_spoc_cbvs` describes: exact ``cadenceno`` match first, else nearest ``TIME``
    within half a cadence, else (cadence numbers that match nothing) linear interpolation."""
    if cadenceno is not None and "CADENCENO" in keys:
        cad = np.asarray(cadenceno, dtype=np.float64)
        matched = np.isin(cad, keys["CADENCENO"][np.isfinite(keys["CADENCENO"])])
        if np.any(matched) or time_btjd is None or "TIME" not in keys:
            return _align_columns(native, keys["CADENCENO"], cad, tol=0.0)
        return _interp_columns(native, keys["TIME"], np.asarray(time_btjd, dtype=np.float64))
    if time_btjd is not None:
        steps = np.diff(np.sort(keys["TIME"][np.isfinite(keys["TIME"])]))
        half = 0.5 * float(np.median(steps[steps > 0.0])) if np.any(steps > 0.0) else 0.0
        return _align_columns(native, keys["TIME"], np.asarray(time_btjd, dtype=np.float64), tol=half)
    return native


def valid_cadences(*arrays: np.ndarray) -> np.ndarray:
    """Boolean mask of cadences where every array is finite.

    Parameters
    ----------
    *arrays : array_like
        Each 1-D, or N-D with cadence on axis 0 (e.g. a basis), all the same length.

    Returns
    -------
    numpy.ndarray of bool, shape (n_cad,)

    Examples
    --------
    >>> ok = valid_cadences(cbv, flux, flux_err)
    """
    ok = None
    for a in arrays:
        a = np.asarray(a)
        f = np.isfinite(a) if a.ndim == 1 else np.all(np.isfinite(a), axis=tuple(range(1, a.ndim)))
        ok = f if ok is None else ok & f
    return ok
