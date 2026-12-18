"""Periodogram analytically marginalised over a systematics basis (Woodbury form).

Model: y = H(nu) a + A w + n,  H = [cos 2 pi nu t, sin 2 pi nu t],  w ~ N(0, Lambda),
n ~ N(0, C = diag(sigma^2)).  A constant column is added to A when ``fit_mean`` with a flat
(infinite-variance) prior.  K_cov = C + A Lambda A^T and, with B = Lambda^-1 + A^T C^-1 A,

    K^-1 = C^-1 - C^-1 A B^-1 A^T C^-1,   G = H^T K^-1 H (2x2),  g = H^T K^-1 y,
    a_hat = G^-1 g,  S = G^-1,  z = a_hat^T G a_hat  (Delta chi^2, 2 dof under the null).

``Lambda=None`` means a flat prior on every column (the Angus, Foreman-Mackey & Johnson 2016
limit). Entries of Lambda^-1 are 0 for flat columns. Leverage eta = det G / det G0, with G0 the
same block when only the constant is marginalised.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular

__all__ = ["Periodogram", "NullCalibration", "periodogram", "calibrate_null",
           "systematics_curve", "lambda_from_coefficients"]


# ----------------------------------------------------------------------------- set-up
@dataclass
class _Op:
    """Pre-factorised operator for one (t, sigma, basis, Lambda) configuration."""
    t: jnp.ndarray
    ci: jnp.ndarray            # C^-1 diagonal (N,)
    a: jnp.ndarray             # (N, Kf) full nuisance matrix, constant first when fit_mean
    chol: jnp.ndarray | None   # lower Cholesky of B (Kf, Kf), None if Kf == 0
    kf: int
    fit_mean: bool


def _lambda_inv(lam, k: int) -> np.ndarray:
    if lam is None:
        return np.zeros((k, k))
    lam = np.asarray(lam, dtype=float)
    if lam.ndim == 1:
        if lam.shape[0] != k:
            raise ValueError(f"Lambda has {lam.shape[0]} entries but the basis has {k} columns")
        return np.diag(np.where(np.isinf(lam), 0.0, 1.0 / np.where(np.isinf(lam), 1.0, lam)))
    if lam.shape != (k, k):
        raise ValueError("Lambda must be None, a (K,) variance vector or a (K, K) covariance")
    return np.linalg.inv(lam)


def _make_op(t, sigma, basis, lam, fit_mean, mean_only=False) -> _Op:
    t = np.asarray(t, float)
    sigma = np.broadcast_to(np.asarray(sigma, float), t.shape)
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(sigma)) and np.all(sigma > 0)):
        raise ValueError("t and sigma must be finite and sigma > 0")
    cols = []
    if fit_mean:
        cols.append(np.ones((t.size, 1)))
    k_b = 0
    if basis is not None and not mean_only:
        basis = np.asarray(basis, float)
        if basis.ndim == 1:
            basis = basis[:, None]
        if basis.shape[0] != t.size:
            raise ValueError("basis must have shape (N, K)")
        if not np.all(np.isfinite(basis)):
            raise ValueError("basis contains non-finite values; drop those cadences first")
        cols.append(basis)
        k_b = basis.shape[1]
    a = np.hstack(cols) if cols else np.zeros((t.size, 0))
    kf = a.shape[1]
    ci = 1.0 / sigma**2
    chol = None
    if kf:
        linv = np.zeros((kf, kf))
        if k_b:
            linv[kf - k_b:, kf - k_b:] = _lambda_inv(lam, k_b)
        b = linv + a.T @ (ci[:, None] * a)
        chol = np.linalg.cholesky(b)
    return _Op(jnp.asarray(t), jnp.asarray(ci), jnp.asarray(a),
               None if chol is None else jnp.asarray(chol), kf, fit_mean)


@jax.jit
def _chunk_nobasis(freqs, t, ci, ys):
    return _chunk_impl(freqs, t, ci, ys, None, None)


@jax.jit
def _chunk_basis(freqs, t, ci, ys, a, chol):
    return _chunk_impl(freqs, t, ci, ys, a, chol)


def _chunk_impl(freqs, t, ci, ys, a, chol):
    """ys (S,N) -> a_hat (S,F,2), cov (F,2,2), z (S,F), det G (F,)."""
    ph = 2.0 * jnp.pi * freqs[:, None] * t[None, :]
    c, s = jnp.cos(ph), jnp.sin(ph)
    cw, sw = c * ci, s * ci
    gcc, gcs, gss = (cw * c).sum(1), (cw * s).sum(1), (sw * s).sum(1)
    g_raw = jnp.stack([ys @ cw.T, ys @ sw.T], axis=-1)              # (S,F,2)
    gmat = jnp.stack([jnp.stack([gcc, gcs], -1), jnp.stack([gcs, gss], -1)], -2)  # (F,2,2)
    if a is not None:
        kf = a.shape[1]
        p = jnp.stack([cw @ a, sw @ a], axis=-1)                    # (F,Kf,2)
        nf = freqs.shape[0]
        q = solve_triangular(chol, p.transpose(1, 0, 2).reshape(kf, -1), lower=True)
        q = q.reshape(kf, nf, 2).transpose(1, 0, 2)                 # (F,Kf,2)
        gmat = gmat - jnp.einsum("fki,fkj->fij", q, q)
        u = solve_triangular(chol, a.T @ (ci[:, None] * ys.T), lower=True)  # (Kf,S)
        g_raw = g_raw - jnp.einsum("fki,ks->sfi", q, u)
    det = gmat[:, 0, 0] * gmat[:, 1, 1] - gmat[:, 0, 1] ** 2
    cov = jnp.stack([jnp.stack([gmat[:, 1, 1], -gmat[:, 0, 1]], -1),
                     jnp.stack([-gmat[:, 0, 1], gmat[:, 0, 0]], -1)], -2) / det[:, None, None]
    ahat = jnp.einsum("fij,sfj->sfi", cov, g_raw)
    z = jnp.einsum("sfi,sfi->sf", g_raw, ahat)
    return ahat, cov, z, det


def _run(op: _Op, freqs, ys, chunk: int):
    ys = jnp.asarray(ys)
    out = []
    for i in range(0, len(freqs), chunk):
        f = jnp.asarray(freqs[i:i + chunk])
        if op.chol is None:
            out.append(_chunk_nobasis(f, op.t, op.ci, ys))
        else:
            out.append(_chunk_basis(f, op.t, op.ci, ys, op.a, op.chol))
    ahat = jnp.concatenate([o[0] for o in out], axis=1)
    cov = jnp.concatenate([o[1] for o in out], axis=0)
    z = jnp.concatenate([o[2] for o in out], axis=1)
    det = jnp.concatenate([o[3] for o in out], axis=0)
    return np.asarray(ahat), np.asarray(cov), np.asarray(z), np.asarray(det)


# ----------------------------------------------------------------------------- public API
@dataclass
class Periodogram:
    """Spectrum at ``freq`` (same units as 1/t). All arrays have one entry per frequency."""
    freq: np.ndarray
    amplitude: np.ndarray       # hypot(a_hat), in the units of y
    z: np.ndarray               # Delta chi^2 (2 dof under a correct null)
    a_hat: np.ndarray           # (F, 2): cos, sin coefficients
    cov: np.ndarray             # (F, 2, 2): S = G^-1
    leverage: np.ndarray        # eta = det G / det G0, 0 < eta <= 1

    @property
    def phase(self) -> np.ndarray:
        return np.arctan2(self.a_hat[:, 1], self.a_hat[:, 0])


def periodogram(t, y, sigma, freqs, basis=None, Lambda=None, fit_mean=True, chunk=128) -> Periodogram:
    """Marginalised periodogram. ``basis`` is (N, K) (or None); ``Lambda`` None (flat priors on
    every column), a (K,) variance vector (``inf`` = flat) or a (K, K) covariance."""
    y = np.asarray(y, float)
    if not np.all(np.isfinite(y)):
        raise ValueError("y contains non-finite values; drop those cadences first")
    freqs = np.atleast_1d(np.asarray(freqs, float))
    op = _make_op(t, sigma, basis, Lambda, fit_mean)
    ahat, cov, z, det = _run(op, freqs, y[None, :], chunk)
    if basis is None:
        eta = np.ones(len(freqs))
    else:
        det0 = _run(_make_op(t, sigma, None, None, fit_mean), freqs, y[None, :], chunk)[3]
        eta = det / det0
    return Periodogram(freqs, np.hypot(ahat[0, :, 0], ahat[0, :, 1]), z[0], ahat[0], cov, eta)


def systematics_curve(t, y, sigma, basis, Lambda=None, fit_mean=True, include_mean=False) -> np.ndarray:
    """Posterior mean A w_hat of the systematics at zero signal (for plotting only):
    w_hat = B^-1 A^T C^-1 y. The constant column is excluded unless ``include_mean``."""
    op = _make_op(t, sigma, basis, Lambda, fit_mean)
    ci, a = np.asarray(op.ci), np.asarray(op.a)
    chol = np.asarray(op.chol)
    b = chol @ chol.T
    w = np.linalg.solve(b, a.T @ (ci * np.asarray(y, float)))
    skip = 0 if (include_mean or not fit_mean) else 1
    return a[:, skip:] @ w[skip:]


def lambda_from_coefficients(coeffs, robust=True, center="zero", floor=1e-12) -> np.ndarray:
    """Diagonal prior variances (K,) from an ensemble of coefficient vectors (n_star, K).
    Robust: (1.4826 MAD)^2, about zero (``center='zero'``, matching a zero-mean prior: uses the
    median absolute value) or about the per-column median (``center='median'``).
    ``robust=False`` uses the plain mean square (about zero) or variance (median->mean)."""
    c = np.asarray(coeffs, float)
    c = c[np.all(np.isfinite(c), axis=1)]
    if center == "zero":
        var = (1.4826 * np.median(np.abs(c), axis=0)) ** 2 if robust else np.mean(c**2, axis=0)
    elif center == "median":
        var = (1.4826 * np.median(np.abs(c - np.median(c, axis=0)), axis=0)) ** 2 if robust else np.var(c, axis=0)
    else:
        raise ValueError("center must be 'zero' or 'median'")
    return np.maximum(var, floor)


@dataclass
class NullCalibration:
    """Empirical null distribution of the statistic, from noise passed through the same operator."""
    freq: np.ndarray
    z: np.ndarray              # (n_sim, F)
    amp2: np.ndarray           # (n_sim, F)
    psd_scale: float           # PSD(nu) = psd_scale * amplitude^2; a convention, NOT Parseval

    def fap_level(self, fap=0.01, per_frequency=False, max_over_freq=False):
        """z threshold exceeded with probability ``fap``. Default: pooled over simulations and
        frequencies (per-trial level). ``per_frequency``: a (F,) array. ``max_over_freq``: the
        level for the maximum over the grid (family-wise false alarm)."""
        if max_over_freq:
            return float(np.quantile(self.z.max(axis=1), 1.0 - fap))
        if per_frequency:
            return np.quantile(self.z, 1.0 - fap, axis=0)
        return float(np.quantile(self.z, 1.0 - fap))

    def noise_amp2(self) -> np.ndarray:
        """Mean null amplitude^2 at each frequency (the marginalised noise floor)."""
        return self.amp2.mean(axis=0)


def calibrate_null(t, sigma, freqs, basis=None, Lambda=None, fit_mean=True, n_sim=500, sampler=None,
                   seed=0, chunk=64) -> NullCalibration:
    """Pass simulated noise through the same operator. ``sampler(rng, n) -> (n_sim, N)`` noise
    draws; default is white N(0, sigma^2). Power-density convention: ``psd_scale = N dt / 2`` with
    dt the median cadence, i.e. the one-sided density of white noise for a flat-mean fit; the
    operator is not unitary, so use ``noise_amp2`` to see the actual floor."""
    t = np.asarray(t, float)
    sigma_a = np.broadcast_to(np.asarray(sigma, float), t.shape)
    rng = np.random.default_rng(seed)
    ys = rng.standard_normal((n_sim, t.size)) * sigma_a if sampler is None else np.asarray(sampler(rng, n_sim), float)
    if ys.shape != (n_sim, t.size):
        raise ValueError("sampler must return shape (n_sim, N)")
    freqs = np.atleast_1d(np.asarray(freqs, float))
    op = _make_op(t, sigma_a, basis, Lambda, fit_mean)
    ahat, _, z, _ = _run(op, freqs, ys, chunk)
    amp2 = ahat[..., 0] ** 2 + ahat[..., 1] ** 2
    dt = float(np.median(np.diff(np.sort(t))))
    return NullCalibration(freqs, z, amp2, 0.5 * t.size * dt)
