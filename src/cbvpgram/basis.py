"""Minimal common-mode basis builder: robust EM-PCA, variable-star screen, choice of K.

The caller supplies an (n_star, n_cad) matrix of normalised light curves (NaN or ``mask=False``
for missing cadences). See the README for the three input options scoped on real data.
Ported and tidied from the scoping scripts (cbvlib.py, s4_screen.py, s5_basis.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["Basis", "ScreenResult", "ChooseKResult", "build_basis", "fit_coefficients",
           "screen_variables", "choose_k"]

UHZ_PER_CPD = 1e6 / 86400.0


def _rsigma(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if x.size else np.nan


def _prep(flux, mask):
    x = np.array(flux, dtype=float, copy=True)
    if x.ndim != 2:
        raise ValueError("flux must be (n_star, n_cad)")
    ok = np.isfinite(x)
    if mask is not None:
        mask = np.asarray(mask, bool)
        if mask.shape != x.shape:
            raise ValueError("mask must have the same shape as flux")
        ok &= mask
    x[~ok] = np.nan
    return x, ok


@dataclass
class Basis:
    """``flux[i] ~ scales[i] * coefficients[i] @ vectors.T``; ``vectors`` has orthonormal columns."""
    vectors: np.ndarray            # (n_cad, K)
    singular_values: np.ndarray    # (K,)
    coefficients: np.ndarray       # (n_star, K), in units of each star's robust scale
    scales: np.ndarray             # (n_star,)

    @property
    def physical_coefficients(self) -> np.ndarray:
        """Coefficients in the units of the input flux (``coefficients * scales``): the ensemble to
        pass to :func:`cbvpgram.lambda_from_coefficients` for a target on the same flux scale."""
        return self.coefficients * self.scales[:, None]


def build_basis(flux, mask=None, k=8, n_iter=15, delta=1.345) -> Basis:
    """Huber-weighted EM-PCA with missing cadences (Bailey 2012 style).

    Rows are normalised by their robust scatter; weights are 1 inside ``delta`` robust sigmas of
    the current model and ``delta/|z|`` outside; masked cadences have weight 0.
    """
    x, obs = _prep(flux, mask)
    m, nt = x.shape
    k = int(min(k, m, nt))
    scales = np.array([max(_rsigma(x[i]), 1e-12) if obs[i].any() else 1.0 for i in range(m)])
    xn = np.where(obs, x, 0.0) / scales[:, None]
    wb = obs.astype(float)
    _, _, vt0 = np.linalg.svd(wb * xn, full_matrices=False)
    v = vt0[:k].T.copy()
    w = wb.copy()
    eye = np.eye(k)
    s = np.zeros(k)
    a = np.zeros((m, k))
    for _ in range(int(n_iter)):
        vtv = (w @ (v[:, :, None] * v[:, None, :]).reshape(nt, -1)).reshape(m, k, k)
        a = np.linalg.solve(vtv + 1e-8 * eye, ((w * xn) @ v)[..., None])[..., 0]
        ata = (w.T @ (a[:, :, None] * a[:, None, :]).reshape(m, -1)).reshape(nt, k, k)
        vn = np.linalg.solve(ata + 1e-6 * eye, ((w * xn).T @ a)[..., None])[..., 0]
        vn[w.sum(0) == 0] = 0.0
        u, s_, vt = np.linalg.svd(a @ vn.T, full_matrices=False)
        v, s = vt[:k].T, s_[:k]
        a = u[:, :k] * s
        r = xn - a @ v.T
        sig = np.array([max(_rsigma(np.where(obs[i], r[i], np.nan)), 1e-3) for i in range(m)])
        z = np.abs(r) / sig[:, None]
        w = wb * np.where(z <= delta, 1.0, delta / np.maximum(z, 1e-12))
    for j in range(k):
        if v[:, j].sum() < 0:
            v[:, j] *= -1
            a[:, j] *= -1
    return Basis(v, s, a, scales)


def fit_coefficients(vectors, y, mask=None, fit_const=True) -> np.ndarray:
    """Least-squares coefficients (K,) of ``y`` on ``vectors`` (n_cad, K) over good cadences; a
    constant is fitted jointly (``fit_const``) and discarded."""
    vectors = np.asarray(vectors, float)
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    if mask is not None:
        ok &= np.asarray(mask, bool)
    h = vectors[ok]
    if fit_const:
        h = np.column_stack([h, np.ones(ok.sum())])
    c = np.linalg.lstsq(h, y[ok], rcond=None)[0]
    return c[: vectors.shape[1]]


# ----------------------------------------------------------------------------- screening
def _sigma_pp(r) -> float:
    d = np.diff(r)
    d = d[np.isfinite(d)]
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)) if d.size else np.nan


def _amp_spectrum(t_s, y, f_hz):
    from astropy.timeseries import LombScargle
    ok = np.isfinite(y)
    yy = y[ok] - np.mean(y[ok])
    p = LombScargle(t_s[ok], yy, fit_mean=False, center_data=False).power(f_hz, normalization="psd", method="fast")
    return np.sqrt(4.0 * p / ok.sum())


def _star_stats(t_days, r, f_uhz, hf_band, ref_band):
    spp = _sigma_pp(r)
    a = _amp_spectrum(t_days * 86400.0, r, f_uhz * 1e-6)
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
    flagged: np.ndarray            # (n_star,) bool
    reasons: list                  # list of str, '' for survivors
    stats: dict = field(default_factory=dict)
    thresholds: dict = field(default_factory=dict)
    history: list = field(default_factory=list)
    n_iter: int = 0

    @property
    def survivors(self) -> np.ndarray:
        return ~self.flagged


def screen_variables(t_days, flux, mask=None, n_modes=3, max_iter=8, tmag=None, ls_snr=6.0,
                     scatter_sigma=5.0, hf_min=1.5, hf_band_uhz=(100.0, 1000.0),
                     ref_band_uhz=(2500.0, 4100.0), fmax_uhz=4160.0, min_valid=0.7,
                     oversample=3) -> ScreenResult:
    """Iteratively remove stars that are variable or noisy, after removing ``n_modes`` common modes
    (rebuilt each pass from the current survivors, so flagged stars cannot contaminate them).

    Flags: ``LS_peak`` (Lomb-Scargle peak S/N above ``ls_snr`` against a running-median local floor),
    ``scatter`` (point-to-point scatter more than ``scatter_sigma`` robust sigmas above the ensemble
    trend, vs ``tmag`` as a quadratic if given, else a constant; high side only), ``HF_band_excess``
    (power in ``hf_band_uhz`` over ``ref_band_uhz``, above max(``hf_min``, survivors' median + 3
    sigma in log); skipped when the bands lie above the Nyquist frequency) and ``low_valid``.
    ``t_days`` in days; bands in micro-Hz. Residuals are cleaned of the common modes only.
    """
    t = np.asarray(t_days, float)
    x, ok = _prep(flux, mask)
    m, nt = x.shape
    if t.shape != (nt,):
        raise ValueError("t_days must have length n_cad")
    dt = np.median(np.diff(np.sort(t)))
    nyq = 0.5 / (dt * 86400.0) * 1e6
    fmax = min(fmax_uhz, 0.98 * nyq)
    span = (t.max() - t.min()) * 86400.0
    f_uhz = np.arange(1e6 / span, fmax, 1e6 / (oversample * span))
    hf_band = ref_band = None
    if hf_band_uhz is not None and ref_band_uhz is not None and max(hf_band_uhz[1], ref_band_uhz[1]) <= fmax:
        hf_band, ref_band = hf_band_uhz, ref_band_uhz
    frac_valid = ok.mean(axis=1)
    surv = np.ones(m, bool)
    hist, rows, reasons, thr = [], [], [""] * m, {}
    for it in range(int(max_iter)):
        b = build_basis(x[surv], ok[surv], k=n_modes)
        res = np.full_like(x, np.nan)
        for i in range(m):
            c = np.zeros(n_modes)
            if ok[i].sum() > n_modes + 1:
                c = fit_coefficients(b.vectors, x[i], ok[i])
            res[i] = x[i] - b.vectors @ c
        rows = [_star_stats(t, res[i], f_uhz, hf_band, ref_band) for i in range(m)]
        stat = {k_: np.array([r[k_] for r in rows]) for k_ in rows[0]}
        lsp = np.log10(np.maximum(stat["sigma_pp"], 1e-300))
        if tmag is not None:
            tm = np.asarray(tmag, float)
            c = np.polyfit(tm, lsp, 2)
            for _ in range(5):
                rr = lsp - np.polyval(c, tm)
                good = np.abs(rr) < 3 * _rsigma(rr)
                c = np.polyfit(tm[good], lsp[good], 2)
            resid = lsp - np.polyval(c, tm)
        else:
            resid = lsp - np.median(lsp[surv])
            for _ in range(5):
                good = np.abs(resid) < 3 * _rsigma(resid)
                resid = lsp - np.median(lsp[good])
        stat["logscatter_resid"] = resid
        thr = dict(ls_snr=ls_snr, scatter=scatter_sigma * _rsigma(resid))
        if hf_band is not None:
            v = np.log10(np.maximum(stat["hf_excess"], 1e-12))[surv]
            iqr = (np.percentile(v, 75) - np.percentile(v, 25)) / 1.349
            thr["hf_excess"] = max(hf_min, 10 ** (np.median(v) + 3 * iqr))
        new_reasons = []
        for i in range(m):
            rs = []
            if stat["ls_snr"][i] > ls_snr:
                rs.append(f"LS_peak(S/N={stat['ls_snr'][i]:.1f}@{stat['ls_freq_uhz'][i]:.1f}uHz)")
            if resid[i] > thr["scatter"]:
                rs.append(f"scatter(+{resid[i]:.2f}dex)")
            if hf_band is not None and stat["hf_excess"][i] > thr["hf_excess"]:
                rs.append(f"HF_band_excess({stat['hf_excess'][i]:.1f})")
            if frac_valid[i] < min_valid:
                rs.append("low_valid")
            new_reasons.append(";".join(rs))
        new_surv = np.array([r == "" for r in new_reasons])
        hist.append(dict(iter=it, n_surv=int(new_surv.sum()), thr=dict(thr)))
        reasons = new_reasons
        done = bool((new_surv == surv).all())
        surv = new_surv
        if done or surv.sum() < max(n_modes + 2, 3):
            break
    stat["frac_valid"] = frac_valid
    return ScreenResult(~surv, reasons, stat, thr, hist, it + 1)


# ----------------------------------------------------------------------------- choice of K
@dataclass
class ChooseKResult:
    k: int                    # 1-SE choice
    k_best: int               # argmin of the mean
    ks: np.ndarray
    rel_mse: np.ndarray       # mean over held-out stars, relative to K=0
    se: np.ndarray
    per_star: np.ndarray      # (n_star, n_K)


def _ridge(h, y, sig, ok, lam):
    hh = np.column_stack([h[ok], np.ones(ok.sum())])
    prior = np.r_[1.0 / lam, 1e-12]
    return np.linalg.solve(hh.T @ hh / sig**2 + np.diag(prior), hh.T @ y[ok] / sig**2)


def choose_k(flux, mask=None, k_max=15, n_folds=5, block=None, nbin=None, n_iter=10, seed=0,
             native=False) -> ChooseKResult:
    """Choose K by cross-validation over held-out stars, 1-SE rule.

    Stars are split into ``n_folds`` groups; for each group the basis (``k_max`` vectors) is built
    from the other stars. A held-out star's ridge coefficients (prior variance S_k^2 / n_train,
    plus a free constant) are fitted on alternate blocks of ``block`` cadences and tested on the
    others, both ways round. The score is the mean squared residual of ``nbin``-cadence bin means
    (``native=True``: unbinned), relative to K=0 (constant only), averaged over stars. The chosen K
    is the smallest whose mean is within one standard error of the minimum.
    """
    x, ok = _prep(flux, mask)
    m, nt = x.shape
    block = int(block or max(nt // 12, 10))
    nbin = int(nbin or max(min(30, block // 2), 1))
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(m), n_folds)
    ks = np.arange(0, k_max + 1)
    bid = (np.arange(nt) // block) % 2
    out = np.full((m, len(ks)), np.nan)
    for fold in folds:
        tr = np.setdiff1d(np.arange(m), fold)
        b = build_basis(x[tr], ok[tr], k=k_max, n_iter=n_iter)
        lam = np.maximum(b.singular_values**2 / len(tr), 1e-12)
        for i in fold:
            okk = ok[i]
            sc = _rsigma(x[i]) if okk.sum() > 3 else np.nan
            if not np.isfinite(sc) or sc <= 0:
                continue
            y = np.where(okk, x[i], 0.0) / sc
            sg = max(_sigma_pp(np.where(okk, y, np.nan)), 1e-6)
            err = np.zeros(len(ks))
            for ph in (0, 1):
                trn, tst = okk & (bid == ph), okk & (bid != ph)
                if trn.sum() <= k_max + 2 or tst.sum() == 0:
                    err[:] = np.nan
                    break
                for a, kk in enumerate(ks):
                    if kk == 0:
                        pred = np.full(nt, y[trn].mean())
                    else:
                        th = _ridge(b.vectors[:, :kk], y, sg, trn, lam[:kk])
                        pred = b.vectors[:, :kk] @ th[:kk] + th[kk]
                    r = np.where(tst, y - pred, np.nan)
                    if native or nbin == 1:
                        err[a] += np.nanmean(r**2)
                    else:
                        n = (nt // nbin) * nbin
                        rr = r[:n].reshape(-1, nbin)
                        cnt = np.isfinite(rr).sum(1)
                        fin = np.isfinite(rr)
                        mm = (np.where(fin, rr, 0.0).sum(1) / np.maximum(cnt, 1))[cnt >= 0.7 * nbin]
                        err[a] += np.mean(mm**2)
            out[i] = err / err[0]
    good = np.all(np.isfinite(out), axis=1)
    out = out[good]
    mean = out.mean(0)
    se = out.std(0, ddof=1) / np.sqrt(len(out))
    kb = int(np.argmin(mean))
    k1 = int(ks[np.flatnonzero(mean <= mean[kb] + se[kb])[0]])
    return ChooseKResult(k1, int(ks[kb]), ks, mean, se, out)
