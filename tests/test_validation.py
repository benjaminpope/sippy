"""Input checks added in the simplification pass: bad inputs raise ValueError with a message that
says what was wrong, instead of a shape error from deep inside numpy or JAX, or a silent NaN."""
import numpy as np
import pytest

import sippy as cp


@pytest.fixture
def lc():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 10, 200)
    A = np.column_stack([np.sin(t / 3), t / 10])
    return dict(t=t, y=rng.standard_normal(200), sigma=np.ones(200), A=A, freqs=np.linspace(0.5, 5, 20))


@pytest.mark.parametrize("change, match", [
    (dict(y=np.zeros(199)), "y must have one value per cadence"),
    (dict(sigma=np.ones(199)), "sigma must be a scalar or have one entry per cadence"),
    (dict(sigma=0.0), "sigma must be finite and positive"),
    (dict(freqs=np.array([1.0, np.nan])), "freqs must be a finite 1-D array"),
    (dict(A=np.ones((199, 2))), r"basis must have shape \(200, K\)"),
    (dict(Lambda=np.ones(3)), "Lambda has 3 entries but the basis has 2 columns"),
    (dict(Lambda=np.array([1.0, -1.0])), "Lambda entries must be positive"),
    (dict(Lambda=np.array([1.0, 0.0])), "Lambda entries must be positive"),
    (dict(Lambda=np.array([[1.0, 0.5], [0.0, 1.0]])), "symmetric"),
    (dict(Lambda=np.array([[1.0, 2.0], [2.0, 1.0]])), "positive definite"),
    (dict(A=np.column_stack([np.sin(np.linspace(0, 10, 200)), np.zeros(200)])), "degenerate"),
])
def test_periodogram_rejects_bad_input(lc, change, match):
    kw = {**lc, **change}
    with pytest.raises(ValueError, match=match):
        cp.periodogram(kw["t"], kw["y"], kw["sigma"], kw["freqs"], basis=kw["A"], Lambda=kw.get("Lambda"))


def test_lambda_needs_a_basis_and_tolerates_rounding_asymmetry(lc):
    with pytest.raises(ValueError, match="Lambda was given without a basis"):
        cp.periodogram(lc["t"], lc["y"], lc["sigma"], lc["freqs"], Lambda=np.ones(2))
    # a covariance symmetric up to rounding (zero off-diagonals off by ~1e-17) is accepted
    lam = np.array([[1.0, 1e-17], [0.0, 4.0]])
    pg = cp.periodogram(lc["t"], lc["y"], lc["sigma"], lc["freqs"], basis=lc["A"], Lambda=lam)
    assert np.all(np.isfinite(pg.z))


def test_periodogram_rejects_nan_time(lc):
    t = lc["t"].copy()
    t[3] = np.nan
    with pytest.raises(ValueError, match="t has 1 non-finite"):
        cp.periodogram(t, lc["y"], lc["sigma"], lc["freqs"])


def test_systematics_curve_and_calibrate_null_checks(lc):
    with pytest.raises(ValueError, match="needs a basis"):
        cp.systematics_curve(lc["t"], lc["y"], 1.0, None, fit_mean=False)
    with pytest.raises(ValueError, match="sampler must return shape"):
        cp.calibrate_null(lc["t"], 1.0, lc["freqs"], n_sim=3, sampler=lambda r, n: np.zeros((n, 5)))
    with pytest.raises(ValueError, match="non-finite"):
        cp.calibrate_null(lc["t"], 1.0, lc["freqs"], n_sim=3, sampler=lambda r, n: np.full((n, 200), np.nan))


def test_lambda_from_coefficients_checks():
    with pytest.raises(ValueError, match=r"\(n_star, K\)"):
        cp.lambda_from_coefficients(np.ones(5))
    with pytest.raises(ValueError, match="all finite"):
        cp.lambda_from_coefficients(np.full((4, 2), np.nan))


def test_fit_coefficients_checks():
    v = np.column_stack([np.sin(np.arange(50.0)), np.cos(np.arange(50.0) / 7)])
    y = v @ [1.0, 2.0] + 3.0
    with pytest.raises(ValueError, match="vectors must have shape"):
        cp.fit_coefficients(v, y[:40])
    with pytest.raises(ValueError, match="mask must have the same shape"):
        cp.fit_coefficients(v, y, mask=np.ones(40, bool))
    mask = np.zeros(50, bool)
    mask[:2] = True
    with pytest.raises(ValueError, match="only 2 good cadences for 3 parameters"):
        cp.fit_coefficients(v, y, mask=mask)
    v_gap = v.copy()
    v_gap[5] = np.nan
    with pytest.raises(ValueError, match="vectors contain non-finite values"):
        cp.fit_coefficients(v_gap, y)
    mask = np.ones(50, bool)
    mask[5] = False
    assert np.all(np.isfinite(cp.fit_coefficients(v_gap, y, mask=mask)))
    # a single vector may be given as 1-D
    np.testing.assert_allclose(cp.fit_coefficients(v[:, 0], v[:, 0] * 2.5 + 1.0), [2.5])


def test_basis_builders_checks():
    rng = np.random.default_rng(1)
    flux = rng.standard_normal((12, 300))
    flux[4] = np.nan
    with pytest.raises(ValueError, match=r"stars \(rows\) \[4\] have no valid cadence"):
        cp.build_basis(flux, k=2)
    with pytest.raises(ValueError, match="k must be at least 1"):
        cp.build_basis(flux[:4], k=0)
    t = np.arange(300) * 0.02
    with pytest.raises(ValueError, match="tmag must have one value per star"):
        cp.screen_variables(t, flux[:4], tmag=np.ones(3))
    with pytest.raises(ValueError, match="max_iter must be at least 1"):
        cp.screen_variables(t, flux[:4], max_iter=0)
    with pytest.raises(ValueError, match="tmag must be finite"):
        cp.screen_variables(t, flux[:4], tmag=np.array([9.0, np.nan, 10.0, 11.0]))
    # n_stars <= n_modes: refuse (4 stars with n_modes=4, and 3 stars with the default n_modes=3)
    with pytest.raises(ValueError, match=r"n_stars = 4 and n_modes = 4"):
        cp.screen_variables(t, flux[:4], n_modes=4)
    with pytest.raises(ValueError, match=r"n_stars = 3 and n_modes = 3.*at least 4 stars"):
        cp.screen_variables(t, flux[:3])
    # one more star than modes is accepted
    assert cp.screen_variables(t, flux[:4], hf_band_uhz=None).flagged.shape == (4,)
    with pytest.raises(ValueError, match="at least 2 stars"):
        cp.choose_k(flux[:1])
    # 10 stars in 5 folds leaves 8 training stars, too few for k_max=15
    with pytest.raises(ValueError, match="k_max=15 but the smallest training fold has only 8"):
        cp.choose_k(rng.standard_normal((10, 300)))


def test_result_repr_is_short(lc):
    pg = cp.periodogram(lc["t"], lc["y"], lc["sigma"], np.linspace(0.5, 5, 5000))
    text = repr(pg)
    assert text.startswith("Periodogram(") and "shape=(5000,)" in text and len(text) < 400
    ramp = cp.ramp_basis(lc["t"], lc["sigma"])
    assert repr(ramp).startswith("RampBasis(vectors=array(shape=(200,")
