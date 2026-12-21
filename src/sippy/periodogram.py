"""Periodogram analytically marginalised over a systematics basis.

Units: ``freqs`` are in cycles per unit of ``t``. With ``t`` in days (BTJD, as everywhere else in
sippy) give ``freqs`` in cycles per day; to work in micro-Hz, divide a micro-Hz grid by
``1e6 / 86400 = 11.574`` (or give ``t`` in seconds and ``freqs`` in Hz). ``y``, ``sigma`` and the
returned amplitudes share one flux unit.

Model, at each test frequency nu (names in brackets are the variables in the code)::

    y = H a + A w + n
    H = [cos 2 pi nu t, sin 2 pi nu t]       (N, 2), the test sinusoid
    A                                        (N, K) nuisance basis [a]; a constant column is put
                                             first when fit_mean, with a flat prior
    w ~ N(0, Lambda)                         nuisance weights, marginalised analytically
    n ~ N(0, C),  C = diag(sigma^2)          white noise [ci = 1 / sigma^2]

Marginalising w gives noise covariance K = C + A Lambda A^T, inverted with the Woodbury identity::

    B = Lambda^-1 + A^T C^-1 A = L L^T                     [chol = L]
    K^-1 = C^-1 - C^-1 A B^-1 A^T C^-1
    G = H^T K^-1 H  (2x2),   g = H^T K^-1 y                [G, g]
    a_hat = G^-1 g,   cov = G^-1,   z = a_hat^T G a_hat

``z`` is the Delta chi^2 of adding the sinusoid (chi^2 with 2 dof under the null). A flat prior
on a column (``Lambda`` entry ``inf``, or ``Lambda=None`` for all columns, the Angus,
Foreman-Mackey & Johnson 2016 limit) puts 0 in Lambda^-1. ``leverage`` is det G / det G0, where
G0 is the same matrix with only the constant marginalised: the fraction of the sinusoid's
information that survives the basis (1 = untouched, 0 = the basis can mimic it completely).
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular

from ._util import MAD_TO_SIGMA, as_basis, as_series, as_sigma, as_times, short_repr

__all__ = ["Periodogram", "NullCalibration", "periodogram", "calibrate_null",
           "systematics_curve", "lambda_from_coefficients"]


# ----------------------------------------------------------------------------- set-up
@dataclass
class _Op:
    """Everything about one (t, sigma, basis, Lambda) set-up that does not depend on y or nu."""
    t: jnp.ndarray
    ci: jnp.ndarray            # C^-1 diagonal (N,)
    a: jnp.ndarray             # (N, Kf) full nuisance matrix, constant first when fit_mean
    chol: jnp.ndarray | None   # lower Cholesky factor L of B (Kf, Kf); None if there are no columns


def _lambda_inv(lam, k: int) -> np.ndarray:
    """Prior precision Lambda^-1 (k, k) from ``Lambda`` (None, a (k,) vector or a (k, k) matrix)."""
    if lam is None:
        return np.zeros((k, k))          # flat prior on every column
    lam = np.asarray(lam, dtype=float)
    if lam.ndim == 1:
        if lam.shape[0] != k:
            raise ValueError(f"Lambda has {lam.shape[0]} entries but the basis has {k} columns; "
                             "give one prior variance per basis column")
        if np.any(np.isnan(lam)) or np.any(lam <= 0):
            raise ValueError("Lambda entries must be positive variances, or inf for a flat prior "
                             "(to fix a column at zero, drop it from the basis instead)")
        flat = np.isinf(lam)
        return np.diag(np.where(flat, 0.0, 1.0 / np.where(flat, 1.0, lam)))
    if lam.shape != (k, k):
        raise ValueError(f"Lambda must be None, a ({k},) variance vector or a ({k}, {k}) covariance, "
                         f"got shape {lam.shape}")
    if not np.all(np.isfinite(lam)):
        raise ValueError("a (K, K) Lambda must be finite (use a (K,) vector with inf for flat priors)")
    d = np.diag(lam)
    if np.any(d <= 0):
        raise ValueError("a (K, K) Lambda must have positive variances on its diagonal")
    # symmetric to rounding, relative to the scale of each pair of columns
    if np.any(np.abs(lam - lam.T) > 1e-10 * np.sqrt(np.outer(d, d))):
        raise ValueError("a (K, K) Lambda must be symmetric")
    try:
        np.linalg.cholesky(lam)
    except np.linalg.LinAlgError:
        raise ValueError("a (K, K) Lambda must be positive definite") from None
    return np.linalg.inv(lam)


def _make_op(t, sigma, basis, lam, fit_mean) -> _Op:
    t = as_times(t)
    sigma = as_sigma(sigma, t)
    cols = [np.ones((t.size, 1))] if fit_mean else []
    k_b = 0
    if basis is None and lam is not None:
        raise ValueError("Lambda was given without a basis; pass basis=... too, or drop Lambda")
    if basis is not None:
        basis = as_basis(basis, t.size)
        if not np.all(np.isfinite(basis)):
            raise ValueError("basis contains non-finite values; drop those cadences first "
                             "(for SPOC CBVs, sippy.spoc.valid_cadences gives the mask)")
        cols.append(basis)
        k_b = basis.shape[1]
        if k_b == 0 and lam is not None:
            raise ValueError("Lambda was given but the basis has no columns; drop Lambda")
    a = np.hstack(cols) if cols else np.zeros((t.size, 0))
    kf = a.shape[1]
    ci = 1.0 / sigma**2
    chol = None
    if kf:
        linv = np.zeros((kf, kf))        # the constant column (if any) keeps a flat prior
        if k_b:
            linv[kf - k_b:, kf - k_b:] = _lambda_inv(lam, k_b)
        b = linv + a.T @ (ci[:, None] * a)
        try:
            chol = np.linalg.cholesky(b)
        except np.linalg.LinAlgError:
            raise ValueError("the basis is degenerate: with flat priors its columns (and the constant, "
                             "if fit_mean) must be linearly independent. Drop collinear columns or give "
                             "them finite prior variances in Lambda") from None
    return _Op(jnp.asarray(t), jnp.asarray(ci), jnp.asarray(a),
               None if chol is None else jnp.asarray(chol))


@jax.jit
def _chunk(freqs, t, ci, ys, a, chol):
    """One block of frequencies. ys (S, N) -> a_hat (S, F, 2), cov (F, 2, 2), z (S, F), det G (F,).

    ``a`` and ``chol`` are None when nothing is marginalised (then K^-1 = C^-1)."""
    phase = 2.0 * jnp.pi * freqs[:, None] * t[None, :]
    c, s = jnp.cos(phase), jnp.sin(phase)                           # H^T, row by row
    cw, sw = c * ci, s * ci                                         # H^T C^-1
    gcc, gcs, gss = (cw * c).sum(1), (cw * s).sum(1), (sw * s).sum(1)
    g = jnp.stack([ys @ cw.T, ys @ sw.T], axis=-1)                  # H^T C^-1 y   (S, F, 2)
    G = jnp.stack([jnp.stack([gcc, gcs], -1), jnp.stack([gcs, gss], -1)], -2)  # H^T C^-1 H (F, 2, 2)
    if a is not None:
        # Woodbury correction: subtract q^T q and q^T u with q = L^-1 A^T C^-1 H, u = L^-1 A^T C^-1 y
        kf = a.shape[1]
        p = jnp.stack([cw @ a, sw @ a], axis=-1)                    # H^T C^-1 A   (F, Kf, 2)
        nf = freqs.shape[0]
        q = solve_triangular(chol, p.transpose(1, 0, 2).reshape(kf, -1), lower=True)
        q = q.reshape(kf, nf, 2).transpose(1, 0, 2)                 # (F, Kf, 2)
        G = G - jnp.einsum("fki,fkj->fij", q, q)
        u = solve_triangular(chol, a.T @ (ci[:, None] * ys.T), lower=True)  # (Kf, S)
        g = g - jnp.einsum("fki,ks->sfi", q, u)
    det = G[:, 0, 0] * G[:, 1, 1] - G[:, 0, 1] ** 2
    cov = jnp.stack([jnp.stack([G[:, 1, 1], -G[:, 0, 1]], -1),      # explicit 2x2 inverse of G
                     jnp.stack([-G[:, 0, 1], G[:, 0, 0]], -1)], -2) / det[:, None, None]
    ahat = jnp.einsum("fij,sfj->sfi", cov, g)
    z = jnp.einsum("sfi,sfi->sf", g, ahat)
    return ahat, cov, z, det


def _run(op: _Op, freqs, ys, chunk: int):
    """Evaluate ``_chunk`` over ``freqs`` in blocks of ``chunk`` (bounds the (F, N) memory)."""
    ys = jnp.asarray(ys)
    a, chol = (None, None) if op.chol is None else (op.a, op.chol)
    blocks = [_chunk(jnp.asarray(freqs[i:i + chunk]), op.t, op.ci, ys, a, chol)
              for i in range(0, len(freqs), chunk)]
    ahat, cov, z, det = (jnp.concatenate([b[j] for b in blocks], axis=ax)
                         for j, ax in enumerate((1, 0, 1, 0)))
    return np.asarray(ahat), np.asarray(cov), np.asarray(z), np.asarray(det)


def _as_freqs(freqs) -> np.ndarray:
    freqs = np.atleast_1d(np.asarray(freqs, float))
    if freqs.ndim != 1 or not np.all(np.isfinite(freqs)):
        raise ValueError("freqs must be a finite 1-D array (cycles per unit of t)")
    return freqs


# ----------------------------------------------------------------------------- public API
@dataclass
class Periodogram:
    """Result of :func:`periodogram`: one entry per test frequency.

    The fitted sinusoid at each frequency is
    ``a_hat[:, 0] cos(2 pi freq t) + a_hat[:, 1] sin(2 pi freq t)
    = amplitude cos(2 pi freq t - phase)``.
    """
    freq: np.ndarray            # (F,) cycles per unit of t (cycles/day for t in days)
    amplitude: np.ndarray       # (F,) semi-amplitude hypot(a_hat), in the units of y
    z: np.ndarray               # (F,) Delta chi^2 of adding the sinusoid (chi^2_2 under the null)
    a_hat: np.ndarray           # (F, 2) cos and sin coefficients, units of y
    cov: np.ndarray             # (F, 2, 2) covariance of a_hat, units of y^2
    leverage: np.ndarray        # (F,) det G / det G0 in (0, 1]: information left after the basis

    __repr__ = short_repr

    @property
    def phase(self) -> np.ndarray:
        """(F,) phase in radians, ``arctan2(a_sin, a_cos)``, as in the class docstring."""
        return np.arctan2(self.a_hat[:, 1], self.a_hat[:, 0])


def periodogram(t, y, sigma, freqs, basis=None, Lambda=None, fit_mean=True, chunk=128) -> Periodogram:
    """Periodogram with a nuisance basis fitted jointly with the sinusoid at every frequency.

    Parameters
    ----------
    t : array_like, shape (N,)
        Times; days in the rest of sippy. Need not be sorted or evenly spaced.
    y : array_like, shape (N,)
        Flux, any unit. Must be finite: drop bad cadences from ``t``, ``y``, ``sigma`` and
        ``basis`` together first.
    sigma : float or array_like, shape (N,)
        Per-cadence uncertainty, in the units of ``y``.
    freqs : array_like, shape (F,)
        Test frequencies in cycles per unit of ``t`` (cycles/day for ``t`` in days;
        micro-Hz / 11.574 = cycles/day). A frequency of 0 has no sine term and gives NaN.
    basis : array_like, shape (N, K) or (N,), optional
        Nuisance vectors, e.g. ``Basis.vectors``, SPOC CBVs from :func:`sippy.load_spoc_cbvs`
        or ``A`` from :func:`sippy.combine_bases`. None (default): no basis.
    Lambda : None or array_like, shape (K,) or (K, K), optional
        Prior on the basis weights. None (default): flat (unconstrained) on every column. A
        (K,) vector of variances in units of y^2 (``inf`` = flat for that column), e.g. from
        :func:`lambda_from_coefficients` or :func:`sippy.combine_bases`; or a (K, K) covariance.
    fit_mean : bool, default True
        Also fit a free constant (almost always wanted).
    chunk : int, default 128
        Frequencies evaluated at once; lower it if memory is short. Does not change results.

    Returns
    -------
    Periodogram
        ``amplitude``, ``z``, ``phase``, ``a_hat``, ``cov`` and ``leverage`` at each frequency.

    Examples
    --------
    >>> pg = sippy.periodogram(t_days, flux, flux_err, f_uhz / 11.574, basis=A, Lambda=lam)
    >>> plt.plot(f_uhz, pg.amplitude)
    """
    t = as_times(t)
    y = as_series("y", y, t.size)
    freqs = _as_freqs(freqs)
    op = _make_op(t, sigma, basis, Lambda, fit_mean)
    ahat, cov, z, det = _run(op, freqs, y[None, :], chunk)
    if basis is None:
        eta = np.ones(len(freqs))
    else:
        det0 = _run(_make_op(t, sigma, None, None, fit_mean), freqs, y[None, :], chunk)[3]
        eta = det / det0
    return Periodogram(freqs, np.hypot(ahat[0, :, 0], ahat[0, :, 1]), z[0], ahat[0], cov, eta)


def systematics_curve(t, y, sigma, basis, Lambda=None, fit_mean=True, include_mean=False) -> np.ndarray:
    """Best-fit systematics ``A w_hat`` at zero signal, for plotting.

    Parameters
    ----------
    t, y, sigma, basis, Lambda, fit_mean
        As in :func:`periodogram`; ``basis`` is required here.
    include_mean : bool, default False
        Add the fitted constant back to the curve.

    Returns
    -------
    numpy.ndarray, shape (N,)
        ``A w_hat`` with ``w_hat = B^-1 A^T C^-1 y``, in the units of ``y``.

    Notes
    -----
    The periodogram does not subtract this curve: it refits the basis jointly with each
    sinusoid.

    Examples
    --------
    >>> plt.plot(t, y - sippy.systematics_curve(t, y, sigma, A, Lambda=lam))
    """
    t = as_times(t)
    y = as_series("y", y, t.size)
    op = _make_op(t, sigma, basis, Lambda, fit_mean)
    if op.chol is None:
        raise ValueError("systematics_curve needs a basis with at least one column (or fit_mean=True)")
    ci, a = np.asarray(op.ci), np.asarray(op.a)
    chol = np.asarray(op.chol)
    b = chol @ chol.T
    w = np.linalg.solve(b, a.T @ (ci * y))
    skip = 0 if (include_mean or not fit_mean) else 1      # column 0 is the constant when fit_mean
    return a[:, skip:] @ w[skip:]


def lambda_from_coefficients(coeffs, robust=True, center="zero", floor=1e-12) -> np.ndarray:
    """Prior variances for ``Lambda`` from an ensemble of fitted coefficients.

    Parameters
    ----------
    coeffs : array_like, shape (n_star, K)
        Fitted coefficients, e.g. ``Basis.physical_coefficients`` (flux units) for a target in
        the same flux units. Rows with any non-finite entry are ignored.
    robust : bool, default True
        Use ``(1.4826 MAD)^2``, so a few unusual stars do not inflate it. False gives the mean
        square (``center='zero'``) or the variance (``center='median'``, about the mean).
    center : {'zero', 'median'}, default 'zero'
        'zero' measures spread about zero, matching the zero-mean prior of :func:`periodogram`
        (the MAD becomes the median of ``|c|``); 'median' measures it about each column's
        median.
    floor : float, default 1e-12
        Variances are clipped below at this value.

    Returns
    -------
    numpy.ndarray, shape (K,)
        Variances in the squared units of ``coeffs``.

    Examples
    --------
    >>> lam = sippy.lambda_from_coefficients(basis.physical_coefficients)
    >>> pg = sippy.periodogram(t, y, sigma, freqs, basis=basis.vectors, Lambda=lam)
    """
    c = np.asarray(coeffs, float)
    if c.ndim != 2:
        raise ValueError(f"coeffs must be (n_star, K), got shape {c.shape}")
    c = c[np.all(np.isfinite(c), axis=1)]
    if c.shape[0] == 0:
        raise ValueError("coeffs has no row (star) whose coefficients are all finite")
    if center == "zero":
        var = (MAD_TO_SIGMA * np.median(np.abs(c), axis=0)) ** 2 if robust else np.mean(c**2, axis=0)
    elif center == "median":
        var = ((MAD_TO_SIGMA * np.median(np.abs(c - np.median(c, axis=0)), axis=0)) ** 2 if robust
               else np.var(c, axis=0))
    else:
        raise ValueError(f"center must be 'zero' or 'median', got {center!r}")
    return np.maximum(var, floor)


@dataclass
class NullCalibration:
    """Result of :func:`calibrate_null`: the statistic for pure noise through the same operator."""
    freq: np.ndarray           # (F,) as given
    z: np.ndarray              # (n_sim, F) Delta chi^2 of each noise draw
    amp2: np.ndarray           # (n_sim, F) amplitude^2 of each noise draw, units of y^2
    psd_scale: float           # PSD(nu) = psd_scale * amplitude^2, units of t; a convention, NOT Parseval

    __repr__ = short_repr

    def fap_level(self, fap=0.01, per_frequency=False, max_over_freq=False):
        """Threshold on ``z`` that noise exceeds with probability ``fap``.

        Default: one number, pooled over simulations and frequencies (the per-trial level).
        ``per_frequency=True``: an (F,) array, one level per frequency. ``max_over_freq=True``:
        one number for the highest peak anywhere on the grid (the family-wise level: use this to
        ask "is the tallest peak real?").
        """
        if max_over_freq:
            return float(np.quantile(self.z.max(axis=1), 1.0 - fap))
        if per_frequency:
            return np.quantile(self.z, 1.0 - fap, axis=0)
        return float(np.quantile(self.z, 1.0 - fap))

    def noise_amp2(self) -> np.ndarray:
        """(F,) mean amplitude^2 of noise at each frequency: the marginalised noise floor."""
        return self.amp2.mean(axis=0)


def calibrate_null(t, sigma, freqs, basis=None, Lambda=None, fit_mean=True, n_sim=500, sampler=None,
                   seed=0, chunk=64) -> NullCalibration:
    """Empirical null distribution: ``n_sim`` noise-only light curves through the same periodogram.

    Parameters
    ----------
    t, sigma, freqs, basis, Lambda, fit_mean, chunk
        As in :func:`periodogram`.
    n_sim : int, default 500
        Number of simulated light curves.
    sampler : callable, optional
        ``sampler(rng, n_sim)`` returning an (n_sim, N) array of noise in the units of ``y``;
        ``rng`` is a ``numpy.random.Generator``. None (default): white N(0, sigma^2).
    seed : int, default 0
        Seed for ``rng``, so results are reproducible.

    Returns
    -------
    NullCalibration
        ``z`` and ``amp2`` of every simulation at every frequency, and ``psd_scale``.

    Notes
    -----
    ``psd_scale = N dt / 2`` with ``dt`` the median cadence (in the units of ``t``) is the
    one-sided density convention for white noise with a flat-mean fit; with a basis the operator
    is not unitary, so look at :meth:`NullCalibration.noise_amp2` for the actual floor.

    Examples
    --------
    >>> cal = sippy.calibrate_null(t, sigma, freqs, basis=A, Lambda=lam, n_sim=300)
    >>> real = pg.z.max() > cal.fap_level(0.01, max_over_freq=True)
    """
    t = as_times(t)
    sigma_a = as_sigma(sigma, t)
    rng = np.random.default_rng(seed)
    if sampler is None:
        ys = rng.standard_normal((n_sim, t.size)) * sigma_a
    else:
        ys = np.asarray(sampler(rng, n_sim), float)
    if ys.shape != (n_sim, t.size):
        raise ValueError(f"sampler must return shape (n_sim, N) = ({n_sim}, {t.size}), got {ys.shape}")
    if not np.all(np.isfinite(ys)):
        raise ValueError("sampler returned non-finite values")
    freqs = _as_freqs(freqs)
    op = _make_op(t, sigma_a, basis, Lambda, fit_mean)
    ahat, _, z, _ = _run(op, freqs, ys, chunk)
    amp2 = ahat[..., 0] ** 2 + ahat[..., 1] ** 2
    dt = float(np.median(np.diff(np.sort(t))))
    return NullCalibration(freqs, z, amp2, 0.5 * t.size * dt)
