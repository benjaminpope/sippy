import numpy as np
import pytest
from astropy.timeseries import LombScargle
from scipy import stats

import cbvpgram as cp


def explicit_ls(t, y, sigma, nu, cols):
    """Weighted LS of [cols, cos, sin]; returns a_hat, cov of (cos, sin), z = a^T S^-1 a."""
    w = 1.0 / sigma**2
    h = np.column_stack(cols + [np.cos(2 * np.pi * nu * t), np.sin(2 * np.pi * nu * t)])
    m = h.T @ (w[:, None] * h)
    th = np.linalg.solve(m, h.T @ (w * y))
    s = np.linalg.inv(m)[-2:, -2:]
    a = th[-2:]
    return a, s, a @ np.linalg.solve(s, a)


def test_no_basis_matches_floating_mean_and_astropy(setup):
    t, y, sg, fr = setup["t"], setup["y"], setup["sigma"], setup["freqs"]
    r = cp.periodogram(t, y, sg, fr)
    for i, nu in enumerate(fr):
        a, s, z = explicit_ls(t, y, sg, nu, [np.ones_like(t)])
        np.testing.assert_allclose(r.a_hat[i], a, rtol=1e-8)
        np.testing.assert_allclose(r.cov[i], s, rtol=1e-8)
        np.testing.assert_allclose(r.z[i], z, rtol=1e-8)
        np.testing.assert_allclose(r.amplitude[i], np.hypot(*a), rtol=1e-8)
    # astropy: standard-normalisation power * chi2_ref = Delta chi^2
    w = 1 / sg**2
    chi_ref = np.sum(w * (y - np.sum(w * y) / w.sum()) ** 2)
    p = LombScargle(t, y, sg, fit_mean=True, center_data=True).power(fr, normalization="standard", method="cython")
    np.testing.assert_allclose(r.z, p * chi_ref, rtol=1e-8)
    np.testing.assert_array_equal(r.leverage, 1.0)


def test_flat_priors_match_joint_least_squares(setup):
    t, y, sg, fr, A = setup["t"], setup["y"], setup["sigma"], setup["freqs"], setup["A"]
    r = cp.periodogram(t, y, sg, fr, basis=A)
    for i, nu in enumerate(fr):
        a, s, z = explicit_ls(t, y, sg, nu, [np.ones_like(t)] + [A[:, j] for j in range(A.shape[1])])
        np.testing.assert_allclose(r.a_hat[i], a, rtol=1e-8)
        np.testing.assert_allclose(r.cov[i], s, rtol=1e-8)
        np.testing.assert_allclose(r.z[i], z, rtol=1e-8)


def test_finite_lambda_matches_dense_solve(setup):
    """Dense check: K0 = C + A Lam A^T; the flat mean is handled exactly by projection,
    K^-1 = K0^-1 - K0^-1 1 (1^T K0^-1 1)^-1 1^T K0^-1 (the infinite-variance limit)."""
    t, y, sg, fr, A = setup["t"], setup["y"], setup["sigma"], setup["freqs"], setup["A"]
    lam = np.array([4.0, 1.0, 9.0, 0.25])
    r = cp.periodogram(t, y, sg, fr, basis=A, Lambda=lam)
    k0 = np.diag(sg**2) + A @ np.diag(lam) @ A.T
    k0i = np.linalg.inv(k0)
    one = np.ones(t.size)
    ki = k0i - np.outer(k0i @ one, one @ k0i) / (one @ k0i @ one)
    for i, nu in enumerate(fr):
        h = np.column_stack([np.cos(2 * np.pi * nu * t), np.sin(2 * np.pi * nu * t)])
        g = h.T @ ki @ h
        a = np.linalg.solve(g, h.T @ ki @ y)
        np.testing.assert_allclose(r.a_hat[i], a, rtol=1e-6)
        np.testing.assert_allclose(r.cov[i], np.linalg.inv(g), rtol=1e-6)
        np.testing.assert_allclose(r.z[i], a @ g @ a, rtol=1e-6)
    # full (K,K) covariance gives the same answer as the diagonal vector
    r2 = cp.periodogram(t, y, sg, fr, basis=A, Lambda=np.diag(lam))
    np.testing.assert_allclose(r2.z, r.z, rtol=1e-9)
    # an infinite variance entry equals a flat column
    r3 = cp.periodogram(t, y, sg, fr, basis=A, Lambda=np.full(4, np.inf))
    np.testing.assert_allclose(r3.z, cp.periodogram(t, y, sg, fr, basis=A).z, rtol=1e-12)


def _simulate(rng, t, sigma, A, lam, nu0, amp, n):
    chol_noise = sigma
    ys = []
    for _ in range(n):
        w = rng.standard_normal(A.shape[1]) * np.sqrt(lam)
        ys.append(amp[0] * np.cos(2 * np.pi * nu0 * t) + amp[1] * np.sin(2 * np.pi * nu0 * t)
                  + 7.0 + A @ w + chol_noise * rng.standard_normal(t.size))
    return np.array(ys)


def test_injection_unbiased_covariance_and_null_chi2(setup):
    t, sg, A = setup["t"], setup["sigma"], setup["A"]
    rng = np.random.default_rng(5)
    lam = np.array([4.0, 1.0, 9.0, 0.25])
    nu0, amp = 0.7, np.array([1.5, -0.8])
    ys = _simulate(rng, t, sg, A, lam, nu0, amp, 200)
    fr = np.array([nu0])
    ah = np.array([cp.periodogram(t, y, sg, fr, basis=A, Lambda=lam).a_hat[0] for y in ys])
    s = cp.periodogram(t, ys[0], sg, fr, basis=A, Lambda=lam).cov[0]
    se = ah.std(axis=0, ddof=1) / np.sqrt(len(ah))
    assert np.all(np.abs(ah.mean(0) - amp) < 3 * se)
    emp = np.cov(ah.T)
    assert np.linalg.norm(emp - s) / np.linalg.norm(s) < 0.2
    np.testing.assert_allclose(np.diag(emp), np.diag(s), rtol=0.3)  # per-element sanity, looser: 200 draws
    # null: z ~ chi2_2
    y0 = _simulate(rng, t, sg, A, lam, nu0, np.zeros(2), 200)
    z = np.array([cp.periodogram(t, y, sg, fr, basis=A, Lambda=lam).z[0] for y in y0])
    assert stats.kstest(z, "chi2", args=(2,)).pvalue > 0.01


def test_leverage(setup):
    t, y, sg, fr, A = setup["t"], setup["y"], setup["sigma"], setup["freqs"], setup["A"]
    r = cp.periodogram(t, y, sg, fr, basis=A)
    assert np.all(r.leverage > 0) and np.all(r.leverage <= 1 + 1e-12)
    assert r.leverage.min() < 0.999  # the basis does cost sensitivity somewhere
    # basis containing the test sinusoid -> leverage ~ 0 at that frequency
    nu0 = 0.7
    Ab = np.column_stack([A, np.cos(2 * np.pi * nu0 * t)])
    rb = cp.periodogram(t, y, sg, np.array([nu0, 2.2]), basis=Ab)
    assert rb.leverage[0] < 1e-8 and rb.leverage[1] > 1e-3
    # rescaling basis columns changes nothing under flat priors
    As = A * np.array([1e3, 1e-2, 5.0, 1.0])
    rs = cp.periodogram(t, y, sg, fr, basis=As)
    np.testing.assert_allclose(rs.leverage, r.leverage, rtol=1e-8)
    np.testing.assert_allclose(rs.z, r.z, rtol=1e-7)


def test_null_calibration_fap_white_noise():
    rng = np.random.default_rng(3)
    t = np.arange(300) * 0.05
    cal = cp.calibrate_null(t, 1.0, np.linspace(0.2, 9.0, 40), n_sim=300, seed=2)
    expect = stats.chi2.isf(0.01, 2)
    assert abs(cal.fap_level(0.01) / expect - 1) < 0.15
    assert cal.noise_amp2().shape == (40,) and cal.psd_scale > 0
    # custom sampler path (red-ish noise) runs through the same operator
    cal2 = cp.calibrate_null(t, 1.0, np.linspace(0.2, 9.0, 10), n_sim=20,
                             sampler=lambda r, n: np.cumsum(r.standard_normal((n, t.size)), 1) * 0.1)
    assert cal2.z.shape == (20, 10)


def test_systematics_curve_and_lambda_helper(setup):
    t, sg, A = setup["t"], setup["sigma"], setup["A"]
    rng = setup["rng"]
    y = A @ np.array([2.0, -1.0, 3.0, 0.5]) + 5.0 + 0.05 * rng.standard_normal(t.size)
    curve = cp.systematics_curve(t, y, 0.05 * np.ones_like(t), A)
    assert np.std(curve - A @ np.array([2.0, -1.0, 3.0, 0.5])) < 0.05
    coeffs = rng.standard_normal((200, 3)) * [1.0, 2.0, 0.5]
    coeffs[0] = 1e6  # an outlier star must not move a robust estimate
    lam = cp.lambda_from_coefficients(coeffs)
    np.testing.assert_allclose(np.sqrt(lam), [1.0, 2.0, 0.5], rtol=0.2)
