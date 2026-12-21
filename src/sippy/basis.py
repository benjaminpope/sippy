"""Common-mode basis from an ensemble of stars: robust EM-PCA, variable-star screen, choice of K.

Input everywhere is an ``(n_star, n_cad)`` matrix ``flux`` of normalised light curves of quiet
comparison stars on one cadence grid, with NaN (or ``mask=False``) marking missing cadences.
Times are in **days**; the screen's frequency bands are in **micro-Hz**.

The model for star i is ``flux[i] ~ scales[i] * coefficients[i] @ vectors.T`` (plus noise), with
``vectors`` (n_cad, K) orthonormal: the K common modes. Typical use::

    screen = sippy.screen_variables(t_days, flux)          # drop variable / noisy stars
    quiet = flux[screen.survivors]
    k = sippy.choose_k(quiet).k                            # how many modes
    basis = sippy.build_basis(quiet, k=k)
    lam = sippy.lambda_from_coefficients(basis.physical_coefficients)
    pg = sippy.periodogram(t_days, y, sigma, freqs_cpd, basis=basis.vectors, Lambda=lam)

Ported and tidied from the scoping scripts (cbvlib.py, s4_screen.py, s5_basis.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ._util import as_basis, robust_sigma as _rsigma, short_repr

__all__ = ["Basis", "ScreenResult", "ChooseKResult", "build_basis", "fit_coefficients",
           "screen_variables", "choose_k"]

UHZ_PER_CPD = 1e6 / 86400.0   # micro-Hz per cycle/day: f_uhz = f_cpd * UHZ_PER_CPD


def _prep(flux, mask):
    """Copy of ``flux`` (n_star, n_cad) with NaN at missing cadences, and the boolean ``ok`` mask."""
    x = np.array(flux, dtype=float, copy=True)
    if x.ndim != 2:
        raise ValueError(f"flux must be (n_star, n_cad), one row per star, got shape {x.shape}")
    ok = np.isfinite(x)
    if mask is not None:
        mask = np.asarray(mask, bool)
        if mask.shape != x.shape:
            raise ValueError(f"mask must have the same shape as flux {x.shape}, got {mask.shape}")
        ok &= mask
    x[~ok] = np.nan
    return x, ok


@dataclass
class Basis:
    """Result of :func:`build_basis`: ``flux[i] ~ scales[i] * coefficients[i] @ vectors.T``.

    Pass ``vectors`` as ``basis`` to :func:`sippy.periodogram` (on the same cadences) and
    ``physical_coefficients`` to :func:`sippy.lambda_from_coefficients` for its ``Lambda``.
    """
    vectors: np.ndarray            # (n_cad, K) orthonormal columns, the common modes
    singular_values: np.ndarray    # (K,)
    coefficients: np.ndarray       # (n_star, K), in units of each star's robust scale
    scales: np.ndarray             # (n_star,) robust scatter of each star, in flux units

    __repr__ = short_repr

    @property
    def physical_coefficients(self) -> np.ndarray:
        """Coefficients in the units of the input flux (``coefficients * scales``): the ensemble to
        pass to :func:`sippy.lambda_from_coefficients` for a target on the same flux scale."""
        return self.coefficients * self.scales[:, None]


def build_basis(flux, mask=None, k=8, n_iter=15, delta=1.345) -> Basis:
    """Common-mode basis vectors from an ensemble of light curves (robust EM-PCA).

    Parameters
    ----------
    flux : array_like, shape (n_star, n_cad)
        Light curves on one cadence grid; NaN marks missing cadences. Every star needs at
        least one valid cadence.
    mask : array_like of bool, shape (n_star, n_cad), optional
        False for cadences to ignore (as well as NaN).
    k : int, default 8
        Number of vectors. Capped at ``min(n_star, n_cad)``.
    n_iter : int, default 15
        EM iterations.
    delta : float, default 1.345
        Huber threshold in robust sigmas; points further from the model are down-weighted by
        ``delta / |residual|``, so a few variable stars or outliers cannot dominate.

    Returns
    -------
    Basis
        ``vectors`` (n_cad, K), ``coefficients`` (n_star, K) and ``scales`` (n_star,).

    Notes
    -----
    Each star is first divided by its robust scatter, so bright and faint stars count equally.
    Missing cadences get zero weight (Bailey 2012 style EM-PCA). The sign of each vector is
    fixed so that it sums to a positive number, which makes runs reproducible.

    Examples
    --------
    >>> basis = sippy.build_basis(flux[screen.survivors], k=6)
    """
    x, obs = _prep(flux, mask)
    m, nt = x.shape
    if not k >= 1:
        raise ValueError(f"k must be at least 1, got {k}")
    empty = np.flatnonzero(~obs.any(axis=1))
    if empty.size:
        raise ValueError(f"stars (rows) {empty.tolist()} have no valid cadence; remove them")
    k = int(min(k, m, nt))
    scales = np.array([max(_rsigma(x[i]), 1e-12) for i in range(m)])   # robust scatter
    xn = np.where(obs, x, 0.0) / scales[:, None]       # normalised flux, 0 where missing
    w_obs = obs.astype(float)                          # 1 where observed, 0 where missing
    _, _, vt0 = np.linalg.svd(w_obs * xn, full_matrices=False)
    v = vt0[:k].T.copy()                               # (n_cad, k) current vectors
    w = w_obs.copy()                                   # (n_star, n_cad) current weights
    eye = np.eye(k)
    s = np.zeros(k)
    a = np.zeros((m, k))                               # (n_star, k) current coefficients
    for _ in range(int(n_iter)):
        # E step: each star's coefficients by weighted least squares, (V^T W_i V) a_i = V^T W_i x_i
        vtv = (w @ (v[:, :, None] * v[:, None, :]).reshape(nt, -1)).reshape(m, k, k)
        a = np.linalg.solve(vtv + 1e-8 * eye, ((w * xn) @ v)[..., None])[..., 0]
        # M step: each cadence's vector entries, (A^T W_t A) v_t = A^T W_t x_t
        ata = (w.T @ (a[:, :, None] * a[:, None, :]).reshape(m, -1)).reshape(nt, k, k)
        vn = np.linalg.solve(ata + 1e-6 * eye, ((w * xn).T @ a)[..., None])[..., 0]
        vn[w.sum(0) == 0] = 0.0
        # re-orthonormalise the vectors
        u, s_, vt = np.linalg.svd(a @ vn.T, full_matrices=False)
        v, s = vt[:k].T, s_[:k]
        a = u[:, :k] * s
        # Huber weights from the residuals in units of each star's robust scatter
        r = xn - a @ v.T
        sig = np.array([max(_rsigma(np.where(obs[i], r[i], np.nan)), 1e-3) for i in range(m)])
        z = np.abs(r) / sig[:, None]
        w = w_obs * np.where(z <= delta, 1.0, delta / np.maximum(z, 1e-12))
    for j in range(k):
        if v[:, j].sum() < 0:
            v[:, j] *= -1
            a[:, j] *= -1
    return Basis(v, s, a, scales)


def fit_coefficients(vectors, y, mask=None, fit_const=True) -> np.ndarray:
    """Least-squares coefficients of one light curve on a basis.

    Parameters
    ----------
    vectors : array_like, shape (n_cad, K) or (n_cad,)
        Basis, e.g. ``Basis.vectors``; a 1-D array is one vector.
    y : array_like, shape (n_cad,)
        Light curve; NaN cadences are ignored.
    mask : array_like of bool, shape (n_cad,), optional
        False for cadences to ignore.
    fit_const : bool, default True
        Fit a constant jointly (the equivalent of ``fit_mean`` elsewhere); it is not returned.

    Returns
    -------
    numpy.ndarray, shape (K,)
        Coefficients in the units of ``y``.

    Examples
    --------
    >>> coeffs = np.array([sippy.fit_coefficients(basis.vectors, f) for f in other_stars])
    """
    y = np.asarray(y, float)
    if y.ndim != 1:
        raise ValueError(f"y must be one light curve (n_cad,), got shape {y.shape}")
    vectors = as_basis(vectors, y.size, name="vectors")
    ok = np.isfinite(y)
    if mask is not None:
        mask = np.asarray(mask, bool)
        if mask.shape != y.shape:
            raise ValueError(f"mask must have the same shape as y {y.shape}, got {mask.shape}")
        ok &= mask
    if not np.all(np.isfinite(vectors[ok])):
        raise ValueError("vectors contain non-finite values on cadences where y is used; exclude "
                         "them with mask (for SPOC CBVs, sippy.spoc.valid_cadences gives it)")
    n_par = vectors.shape[1] + bool(fit_const)
    if ok.sum() < n_par:
        raise ValueError(f"only {ok.sum()} good cadences for {n_par} parameters")
    h = vectors[ok]
    if fit_const:
        h = np.column_stack([h, np.ones(ok.sum())])
    c = np.linalg.lstsq(h, y[ok], rcond=None)[0]
    return c[: vectors.shape[1]]


# ----------------------------------------------------------------------------- screening
def _sigma_pp(r) -> float:
    """Point-to-point scatter: robust sigma of first differences, divided by sqrt(2)."""
    return _rsigma(np.diff(r)) / np.sqrt(2)


def _amp_spectrum(t_s, y, f_hz):
    """Lomb-Scargle amplitude spectrum (units of y) of the finite cadences; t in s, f in Hz."""
    from astropy.timeseries import LombScargle
    ok = np.isfinite(y)
    yy = y[ok] - np.mean(y[ok])
    p = LombScargle(t_s[ok], yy, fit_mean=False, center_data=False).power(f_hz, normalization="psd", method="fast")
    return np.sqrt(4.0 * p / ok.sum())


def _star_stats(t_days, r, f_uhz, hf_band, ref_band):
    """Screening statistics of one star's residual light curve ``r``."""
    spp = _sigma_pp(r)
    a = _amp_spectrum(t_days * 86400.0, r, f_uhz * 1e-6)
    # local noise floor: median amplitude in bins ~14% wide in frequency (at least 15 grid steps)
    df = f_uhz[1] - f_uhz[0]
    edges = [f_uhz[0]]
    while edges[-1] < f_uhz[-1]:
        edges.append(edges[-1] + max(0.14 * edges[-1], 15 * df))
    idx = np.digitize(f_uhz, np.array(edges))
    loc = np.zeros_like(a)
    for b in np.unique(idx):
        sel = idx == b
        loc[sel] = np.median(a[sel]) * 1.065
    snr = a / loc
    j = int(np.argmax(snr))
    hf = np.nan
    if hf_band is not None and ref_band is not None:
        h = (f_uhz > hf_band[0]) & (f_uhz < hf_band[1])
        w = (f_uhz > ref_band[0]) & (f_uhz < ref_band[1])
        if h.sum() > 2 and w.sum() > 2:
            hf = float(np.mean(a[h] ** 2) / np.mean(a[w] ** 2))
    return dict(sigma_pp=spp, ls_snr=float(snr[j]), ls_freq_uhz=float(f_uhz[j]), hf_excess=hf)


@dataclass
class ScreenResult:
    """Result of :func:`screen_variables`. Use ``flux[result.survivors]`` for the quiet stars.

    ``stats`` holds one (n_star,) array per statistic: ``sigma_pp`` (point-to-point scatter),
    ``ls_snr`` and ``ls_freq_uhz`` (highest Lomb-Scargle peak), ``hf_excess`` (band power
    ratio, NaN when not computed), ``logscatter_resid`` (log10 scatter above the ensemble trend)
    and ``frac_valid``. ``thresholds`` are those of the last pass; ``history`` has one entry
    per pass.
    """
    flagged: np.ndarray            # (n_star,) bool, True = rejected
    reasons: list                  # (n_star,) str: why each star was flagged, '' for survivors
    stats: dict = field(default_factory=dict)
    thresholds: dict = field(default_factory=dict)
    history: list = field(default_factory=list)
    n_iter: int = 0

    __repr__ = short_repr

    @property
    def survivors(self) -> np.ndarray:
        """(n_star,) bool, True for the stars that passed."""
        return ~self.flagged


def _frequency_grid_uhz(t_days, fmax_uhz, oversample):
    """Oversampled frequency grid (micro-Hz) from 1/span up to ``fmax_uhz`` or 0.98 Nyquist."""
    dt = np.median(np.diff(np.sort(t_days)))
    nyq = 0.5 / (dt * 86400.0) * 1e6
    fmax = min(fmax_uhz, 0.98 * nyq)
    span = (t_days.max() - t_days.min()) * 86400.0
    return np.arange(1e6 / span, fmax, 1e6 / (oversample * span)), fmax


def _common_mode_residuals(x, ok, surv, n_modes):
    """Each star minus its fit to ``n_modes`` common modes built from the survivors only."""
    b = build_basis(x[surv], ok[surv], k=n_modes)
    res = np.full_like(x, np.nan)
    for i in range(x.shape[0]):
        c = np.zeros(b.vectors.shape[1])   # fewer than n_modes if there are fewer survivors
        if ok[i].sum() > n_modes + 1:
            c = fit_coefficients(b.vectors, x[i], ok[i])
        res[i] = x[i] - b.vectors @ c
    return res


def _log_scatter_residual(lsp, tmag, surv):
    """log10 scatter minus the ensemble trend: a quadratic in ``tmag`` if given, else the
    median; both refitted five times with 3-sigma clipping."""
    if tmag is not None:
        tm = np.asarray(tmag, float)
        c = np.polyfit(tm, lsp, 2)
        for _ in range(5):
            rr = lsp - np.polyval(c, tm)
            good = np.abs(rr) < 3 * _rsigma(rr)
            c = np.polyfit(tm[good], lsp[good], 2)
        return lsp - np.polyval(c, tm)
    resid = lsp - np.median(lsp[surv])
    for _ in range(5):
        good = np.abs(resid) < 3 * _rsigma(resid)
        resid = lsp - np.median(lsp[good])
    return resid


def _flag_reasons(stat, thr, frac_valid, min_valid, use_hf) -> list:
    """One string per star listing every test it failed ('' if none)."""
    resid = stat["logscatter_resid"]
    reasons = []
    for i in range(len(resid)):
        rs = []
        if stat["ls_snr"][i] > thr["ls_snr"]:
            rs.append(f"LS_peak(S/N={stat['ls_snr'][i]:.1f}@{stat['ls_freq_uhz'][i]:.1f}uHz)")
        if resid[i] > thr["scatter"]:
            rs.append(f"scatter(+{resid[i]:.2f}dex)")
        if use_hf and stat["hf_excess"][i] > thr["hf_excess"]:
            rs.append(f"HF_band_excess({stat['hf_excess'][i]:.1f})")
        if frac_valid[i] < min_valid:
            rs.append("low_valid")
        reasons.append(";".join(rs))
    return reasons


def screen_variables(t_days, flux, mask=None, n_modes=3, max_iter=8, tmag=None, ls_snr=6.0,
                     scatter_sigma=5.0, hf_min=1.5, hf_band_uhz=(100.0, 1000.0),
                     ref_band_uhz=(2500.0, 4100.0), fmax_uhz=4160.0, min_valid=0.7,
                     oversample=3) -> ScreenResult:
    """Flag variable or noisy stars in an ensemble, so the basis is built from quiet ones.

    Parameters
    ----------
    t_days : array_like, shape (n_cad,)
        Times in **days**.
    flux : array_like, shape (n_star, n_cad)
        Light curves; NaN (or ``mask=False``) marks missing cadences.
    mask : array_like of bool, shape (n_star, n_cad), optional
        False for cadences to ignore.
    n_modes : int, default 3
        Common modes removed before the tests (rebuilt every pass from the current survivors,
        so flagged stars cannot contaminate them). The ensemble must have more stars than
        ``n_modes``; otherwise a ``ValueError`` is raised (the modes would span every star).
    max_iter : int, default 8
        Maximum number of passes; stops early when the survivors stop changing.
    tmag : array_like, shape (n_star,), optional
        TESS magnitudes; the scatter test then compares each star with a quadratic trend in
        magnitude instead of with the ensemble median.
    ls_snr : float, default 6.0
        Threshold of the ``LS_peak`` test (see Notes).
    scatter_sigma : float, default 5.0
        Threshold of the ``scatter`` test, in robust sigmas.
    hf_min : float, default 1.5
        Lowest threshold of the ``HF_band_excess`` test.
    hf_band_uhz, ref_band_uhz : tuple of float or None
        Frequency bands (low, high) in **micro-Hz** of the ``HF_band_excess`` test; None skips it.
    fmax_uhz : float, default 4160.0
        Highest frequency searched, in **micro-Hz** (capped at 0.98 of the Nyquist frequency).
    min_valid : float, default 0.7
        Lowest fraction of cadences present before a star is flagged ``low_valid``.
    oversample : int, default 3
        Oversampling of the Lomb-Scargle frequency grid.

    Returns
    -------
    ScreenResult
        ``flagged``, ``survivors``, ``reasons`` and the statistics behind them.

    Notes
    -----
    A star is flagged, with the reason recorded, for any of:

    * ``LS_peak``: highest Lomb-Scargle peak above ``ls_snr`` times the local median amplitude;
    * ``scatter``: point-to-point scatter more than ``scatter_sigma`` robust sigmas above the
      ensemble trend (high side only);
    * ``HF_band_excess``: power in ``hf_band_uhz`` over power in ``ref_band_uhz`` above
      max(``hf_min``, survivors' median + 3 sigma in log); skipped when the bands lie above the
      Nyquist frequency, or when either band is None;
    * ``low_valid``: fewer than ``min_valid`` of the cadences present.

    Examples
    --------
    >>> screen = sippy.screen_variables(t_days, flux, tmag=tmag)
    >>> quiet = flux[screen.survivors]
    >>> print(screen.flagged.sum(), "flagged:", [r for r in screen.reasons if r])
    """
    t = np.asarray(t_days, float)
    x, ok = _prep(flux, mask)
    m, nt = x.shape
    if t.shape != (nt,):
        raise ValueError(f"t_days must have length n_cad = {nt} (one time per column of flux), "
                         f"got shape {t.shape}")
    if not np.all(np.isfinite(t)):
        raise ValueError("t_days must be finite")
    if tmag is not None and np.shape(tmag) != (m,):
        raise ValueError(f"tmag must have one value per star (shape ({m},)), got shape {np.shape(tmag)}")
    if tmag is not None and not np.all(np.isfinite(np.asarray(tmag, float))):
        raise ValueError("tmag must be finite for every star (drop stars without a magnitude)")
    if not (n_modes >= 1 and max_iter >= 1):
        raise ValueError("n_modes and max_iter must be at least 1")
    if m <= n_modes:
        raise ValueError(
            f"screen_variables needs more stars than common modes: got n_stars = {m} and "
            f"n_modes = {n_modes}. With n_stars <= n_modes the modes span every star, so the "
            f"residuals are rounding noise and the screen is meaningless. Pass at least "
            f"{n_modes + 1} stars (preferably many more), or lower n_modes.")
    f_uhz, fmax = _frequency_grid_uhz(t, fmax_uhz, oversample)
    use_hf = (hf_band_uhz is not None and ref_band_uhz is not None
              and max(hf_band_uhz[1], ref_band_uhz[1]) <= fmax)
    hf_band, ref_band = (hf_band_uhz, ref_band_uhz) if use_hf else (None, None)
    frac_valid = ok.mean(axis=1)
    surv = np.ones(m, bool)
    hist = []
    for it in range(int(max_iter)):
        res = _common_mode_residuals(x, ok, surv, n_modes)
        rows = [_star_stats(t, res[i], f_uhz, hf_band, ref_band) for i in range(m)]
        stat = {k_: np.array([r[k_] for r in rows]) for k_ in rows[0]}
        lsp = np.log10(np.maximum(stat["sigma_pp"], 1e-300))
        stat["logscatter_resid"] = resid = _log_scatter_residual(lsp, tmag, surv)
        thr = dict(ls_snr=ls_snr, scatter=scatter_sigma * _rsigma(resid))
        if use_hf:
            v = np.log10(np.maximum(stat["hf_excess"], 1e-12))[surv]
            iqr = (np.percentile(v, 75) - np.percentile(v, 25)) / 1.349
            thr["hf_excess"] = max(hf_min, 10 ** (np.median(v) + 3 * iqr))
        reasons = _flag_reasons(stat, thr, frac_valid, min_valid, use_hf)
        new_surv = np.array([r == "" for r in reasons])
        hist.append(dict(iter=it, n_surv=int(new_surv.sum()), thr=dict(thr)))
        done = bool((new_surv == surv).all())
        surv = new_surv
        if done or surv.sum() < max(n_modes + 2, 3):
            break
    stat["frac_valid"] = frac_valid
    return ScreenResult(~surv, reasons, stat, thr, hist, it + 1)


# ----------------------------------------------------------------------------- choice of K
@dataclass
class ChooseKResult:
    """Result of :func:`choose_k`. Use ``k``; plot ``rel_mse`` +/- ``se`` against ``ks`` to see why."""
    k: int                    # chosen K: the smallest within one standard error of the best
    k_best: int               # K with the lowest mean held-out error
    ks: np.ndarray            # (n_K,) K values tried, 0..k_max
    rel_mse: np.ndarray       # (n_K,) mean held-out error relative to K=0
    se: np.ndarray            # (n_K,) its standard error
    per_star: np.ndarray      # (n_star_used, n_K) each held-out star's relative error

    __repr__ = short_repr


def _ridge(h, y, sig, ok, lam):
    """Ridge fit of y on [h, 1] over cadences ``ok``: prior variances ``lam``, free constant."""
    hh = np.column_stack([h[ok], np.ones(ok.sum())])
    prior = np.r_[1.0 / lam, 1e-12]
    return np.linalg.solve(hh.T @ hh / sig**2 + np.diag(prior), hh.T @ y[ok] / sig**2)


def _binned_mse(r, nbin):
    """Mean square of ``nbin``-cadence bin means of ``r`` (NaN = not tested), over bins at least
    70% filled."""
    n = (r.size // nbin) * nbin
    rr = r[:n].reshape(-1, nbin)
    fin = np.isfinite(rr)
    cnt = fin.sum(1)
    means = (np.where(fin, rr, 0.0).sum(1) / np.maximum(cnt, 1))[cnt >= 0.7 * nbin]
    return np.mean(means**2)


def _held_out_errors(y, ok, sig, half, vectors, lam, ks, k_max, nbin):
    """Test error of one held-out star for each K in ``ks``, fitting on one ``half`` of the
    cadence blocks and testing on the other, both ways round; None if it has too few cadences.
    ``nbin`` 1 means unbinned."""
    nt = y.size
    err = np.zeros(len(ks))
    for ph in (0, 1):
        trn, tst = ok & (half == ph), ok & (half != ph)
        if trn.sum() <= k_max + 2 or tst.sum() == 0:
            return None
        for a, kk in enumerate(ks):
            if kk == 0:
                pred = np.full(nt, y[trn].mean())
            else:
                th = _ridge(vectors[:, :kk], y, sig, trn, lam[:kk])
                pred = vectors[:, :kk] @ th[:kk] + th[kk]
            r = np.where(tst, y - pred, np.nan)
            err[a] += np.nanmean(r**2) if nbin == 1 else _binned_mse(r, nbin)
    return err


def choose_k(flux, mask=None, k_max=15, n_folds=5, block=None, nbin=None, n_iter=10, seed=0,
             native=False) -> ChooseKResult:
    """Choose the number of basis vectors K by cross-validation over held-out stars (1-SE rule).

    Parameters
    ----------
    flux : array_like, shape (n_star, n_cad)
        The ensemble, as for :func:`build_basis` (screen it first).
    mask : array_like of bool, shape (n_star, n_cad), optional
        False for cadences to ignore.
    k_max : int, default 15
        Largest K tried; every K from 0 to ``k_max`` is scored.
    n_folds : int, default 5
        Stars are split into this many groups; each group is held out in turn and the basis is
        built from the others.
    block : int, optional
        Cadences per block; a held-out star is fitted on alternate blocks and tested on the
        others, then the other way round. Default ``max(n_cad // 12, 10)``.
    nbin : int, optional
        The score is the mean square of ``nbin``-cadence bin means of the test residuals, so it
        measures the slow systematics the basis is for rather than white noise. Default
        ``max(min(30, block // 2), 1)``.
    n_iter : int, default 10
        EM iterations for each basis.
    seed : int, default 0
        Seeds the split into folds.
    native : bool, default False
        Score unbinned residuals instead of bin means.

    Returns
    -------
    ChooseKResult
        ``k`` (the choice), ``k_best`` and the scores behind them.

    Notes
    -----
    The held-out fit is a ridge fit (prior variance S_k^2 / n_train per vector, plus a free
    constant). Scores are relative to K=0 (constant only) and averaged over stars; ``k`` is the
    smallest K whose mean is within one standard error of the minimum.

    Examples
    --------
    >>> r = sippy.choose_k(flux[screen.survivors], k_max=10)
    >>> r.k, r.k_best
    """
    x, ok = _prep(flux, mask)
    m, nt = x.shape
    if m < 2 or n_folds < 2:
        raise ValueError("choose_k needs at least 2 stars and n_folds >= 2")
    block = int(block or max(nt // 12, 10))
    nbin = int(nbin or max(min(30, block // 2), 1))
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(m), n_folds)
    k_avail = min(m - max(len(f) for f in folds), nt)   # rank of the smallest training basis
    if k_max > k_avail:
        raise ValueError(f"k_max={k_max} but the smallest training fold has only {k_avail} stars "
                         f"(or cadences), so at most {k_avail} vectors; lower k_max or n_folds, "
                         "or add stars")
    ks = np.arange(0, k_max + 1)
    half = (np.arange(nt) // block) % 2                 # alternate blocks: 0, 1, 0, 1, ...
    out = np.full((m, len(ks)), np.nan)
    for fold in folds:
        train = np.setdiff1d(np.arange(m), fold)
        b = build_basis(x[train], ok[train], k=k_max, n_iter=n_iter)
        lam = np.maximum(b.singular_values**2 / len(train), 1e-12)
        for i in fold:
            sc = _rsigma(x[i]) if ok[i].sum() > 3 else np.nan
            if not np.isfinite(sc) or sc <= 0:
                continue
            y = np.where(ok[i], x[i], 0.0) / sc
            sg = max(_sigma_pp(np.where(ok[i], y, np.nan)), 1e-6)
            err = _held_out_errors(y, ok[i], sg, half, b.vectors, lam, ks, k_max, 1 if native else nbin)
            if err is not None:
                out[i] = err / err[0]
    out = out[np.all(np.isfinite(out), axis=1)]
    if len(out) < 2:
        raise ValueError(f"only {len(out)} stars could be scored (each needs more than k_max + 2 "
                         "valid cadences in each half); lower k_max or block, or add stars")
    mean = out.mean(0)
    se = out.std(0, ddof=1) / np.sqrt(len(out))
    kb = int(np.argmin(mean))
    k1 = int(ks[np.flatnonzero(mean <= mean[kb] + se[kb])[0]])
    return ChooseKResult(k1, int(ks[kb]), ks, mean, se, out)
