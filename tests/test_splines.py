import numpy as np
import pytest
from scipy.interpolate import BSpline

import sippy

DT = 1.0 / 720.0  # 2-minute cadence in days
UHZ_PER_CPD = 1e6 / 86400.0


def _gapped_times() -> np.ndarray:
    """Uneven runs: a long run with a short (0.1 d) hole and dropped cadences, two more runs after
    gaps of 0.2 d and 1 d, and one run shorter than the knot spacing."""
    rng = np.random.default_rng(1)
    runs, t0 = [], 1500.0
    for n, gap in ((3000, 0.2), (1700, 1.0), (100, 0.3), (2500, 0.0)):
        run = t0 + np.arange(n) * DT
        runs.append(run)
        t0 = float(run[-1]) + gap
    runs[0] = np.delete(runs[0], np.arange(1000, 1072))
    t = np.concatenate(runs)
    return t[rng.random(t.size) > 0.02]


def _reference_columns(t_d: np.ndarray) -> np.ndarray:
    """Independent construction of the reference design: cubic B-splines, knots every 0.25 d in
    each run between gaps of more than 0.15 d, first column dropped, unit RMS."""
    brk = np.r_[0, np.flatnonzero(np.diff(t_d) > 0.15) + 1, len(t_d)]
    cols, first = [], True
    for a, b in zip(brk[:-1], brk[1:]):
        x = t_d[a:b]
        n_int = max(1, int(np.ceil((x[-1] - x[0]) / 0.25)))
        kn = np.linspace(x[0], x[-1], n_int + 1)
        kn = np.r_[[kn[0]] * 3, kn, [kn[-1]] * 3]
        design = BSpline.design_matrix(x, kn, 3).toarray()
        full = np.zeros((len(t_d), design.shape[1]))
        full[a:b] = design
        if first:
            full = full[:, 1:]
            first = False
        cols.append(full)
    X = np.column_stack(cols)
    return X / np.sqrt((X * X).mean(0))


def test_columns_match_reference_construction():
    t = _gapped_times()
    sp = sippy.spline_basis(t, 100.0, fit_mean=False)  # uncentred, every column kept
    ref = _reference_columns(t)
    assert len(sp.segments) == 4
    assert sp.vectors[:, 1:].shape == ref.shape
    np.testing.assert_allclose(sp.vectors[:, 1:], ref, rtol=0, atol=1e-12)
    assert np.all(np.isinf(sp.Lambda))
    assert len(sp.labels) == sp.Lambda.size == ref.shape[1] + 1
    assert sippy.spline_basis(t, 100.0).labels == sp.labels[1:]


@pytest.mark.parametrize("fit_mean", [True, False])
def test_column_count_and_rank(fit_mean):
    t = _gapped_times()
    sp = sippy.spline_basis(t, 100.0, fit_mean=fit_mean)
    ref = _reference_columns(t)
    assert sp.vectors.shape[1] == ref.shape[1] + (0 if fit_mean else 1)
    if fit_mean:
        design = np.column_stack([np.ones(t.size), sp.vectors])
    else:
        design = sp.vectors
        w = np.linalg.lstsq(design, np.ones(t.size), rcond=None)[0]
        np.testing.assert_allclose(design @ w, 1.0, atol=1e-10)  # the splines carry the mean
    assert np.linalg.matrix_rank(design) == design.shape[1]


@pytest.mark.parametrize("fit_mean", [True, False])
def test_recovers_sinusoid_on_slow_drift(fit_mean):
    t = _gapped_times()
    rng = np.random.default_rng(2)
    sigma = 10.0
    freq = 100.0 / UHZ_PER_CPD
    vector = np.cumsum(rng.standard_normal(t.size))
    drift = (800.0 * np.sin(2 * np.pi * (t - t[0]) / 3.0) + 150.0 * (t - t[0])
             + 300.0 * (t > t[0] + 6.0) + 5.0 * vector)
    y = 100.0 * np.cos(2 * np.pi * freq * t + 0.7) + drift + rng.normal(0.0, sigma, t.size)

    sp = sippy.spline_basis(t, sigma, fit_mean=fit_mean)
    A, lam = sippy.combine_bases(vector, None, sp)
    pg = sippy.periodogram(t, y, sigma, [freq], basis=A, Lambda=lam, fit_mean=fit_mean)
    assert pg.amplitude[0] == pytest.approx(100.0, rel=0.01)


def test_periodogram_matches_uncentred_reference():
    t = _gapped_times()
    rng = np.random.default_rng(4)
    y = rng.normal(0.0, 10.0, t.size) + 200.0 * np.sin(2 * np.pi * (t - t[0]) / 3.0)
    freqs = np.array([30.0, 60.0, 100.0, 1000.0]) / UHZ_PER_CPD
    sp = sippy.spline_basis(t, 10.0)
    got = sippy.periodogram(t, y, 10.0, freqs, basis=sp.vectors, Lambda=sp.Lambda)
    want = sippy.periodogram(t, y, 10.0, freqs, basis=_reference_columns(t))
    np.testing.assert_allclose(got.a_hat, want.a_hat, rtol=1e-8)
    np.testing.assert_allclose(got.z, want.z, rtol=1e-8)
    np.testing.assert_allclose(got.leverage, want.leverage, rtol=1e-8)


@pytest.mark.parametrize("fit_mean", [True, False])
def test_array_sigma_sets_the_column_weights(fit_mean):
    t = _gapped_times()
    sigma = np.random.default_rng(5).uniform(1.0, 30.0, t.size)
    sp = sippy.spline_basis(t, sigma, fit_mean=fit_mean)
    p = sigma**-2 / np.sum(sigma**-2)
    np.testing.assert_allclose(np.sqrt(p @ sp.vectors**2), 1.0, rtol=1e-12)
    if fit_mean:
        np.testing.assert_allclose(p @ sp.vectors, 0.0, atol=1e-12)


def test_systematics_curve_removes_only_the_weighted_mean():
    t = _gapped_times()
    sigma = np.random.default_rng(6).uniform(1.0, 30.0, t.size)
    x = (t - t[0]) / (t[-1] - t[0])
    y = 5000.0 - 3000.0 * x + 800.0 * x**3  # a cubic, so the splines hold it exactly
    sp = sippy.spline_basis(t, sigma)
    curve = sippy.systematics_curve(t, y, sigma, sp.vectors, Lambda=sp.Lambda)
    np.testing.assert_allclose(curve, y - np.average(y, weights=sigma**-2), atol=1e-6)


def test_each_segment_spans_the_piecewise_cubics():
    """Independent of BSpline: truncated powers at equally spaced knots, per segment."""
    t = _gapped_times()
    sp = sippy.spline_basis(t, 1.0, fit_mean=False)
    for a, b in sp.segments:
        u = (t[a:b] - t[a]) / (t[b - 1] - t[a])
        n_int = max(1, int(np.ceil((t[b - 1] - t[a]) / 0.25)))
        cubics = [u**k for k in range(4)]
        cubics += [np.clip(u - m / n_int, 0.0, None) ** 3 for m in range(1, n_int)]
        cubics = np.column_stack(cubics)
        inside = sp.vectors[a:b][:, np.any(sp.vectors[a:b] != 0.0, axis=0)]
        assert inside.shape[1] == cubics.shape[1]
        fit = inside @ np.linalg.lstsq(inside, cubics, rcond=None)[0]
        np.testing.assert_allclose(fit, cubics, rtol=0, atol=1e-10)


def test_leverage_follows_the_knot_spacing():
    t = np.arange(7200) * DT  # 10 d

    def leverage(knot_hours, f_uhz):
        sp = sippy.spline_basis(t, 1.0, knot_hours=knot_hours)
        return sippy.periodogram(t, np.zeros(t.size), 1.0, np.asarray(f_uhz) / UHZ_PER_CPD,
                                 basis=sp.vectors, Lambda=sp.Lambda).leverage

    low, high = np.linspace(2.0, 18.0, 50), np.linspace(60.0, 300.0, 50)
    assert leverage(6.0, low).max() < 0.05
    assert leverage(6.0, high).min() > 0.9
    assert leverage(3.0, 2 * low).max() < 0.05
    assert leverage(12.0, high / 2).min() > 0.9


@pytest.mark.parametrize("t, kwargs", [
    # 1 h knots and a hole shorter than gap: two splines see only the second cadence
    (np.r_[0.0, DT, DT + 0.14 + np.arange(3000) * DT], {"knot_hours": 1.0}),
    # the same with the default knots and a raised gap
    (np.r_[0.0, DT, DT + 0.9 + np.arange(3000) * DT], {"gap": 1.0}),
])
def test_dependent_columns_raise(t, kwargs):
    with pytest.raises(ValueError, match="segment 0 .*linearly dependent"):
        sippy.spline_basis(t, 1.0, **kwargs)


def test_splines_with_no_cadences_are_dropped():
    t = np.r_[np.arange(720) * DT, 2.5 + np.arange(720) * DT]  # a 1.5 d hole inside one segment
    sp = sippy.spline_basis(t, 1.0, gap=2.0)
    assert len(sp.segments) == 1
    assert sp.vectors.shape[1] < 14 + 3 - 1
    design = np.column_stack([np.ones(t.size), sp.vectors])
    assert np.linalg.matrix_rank(design) == design.shape[1]


def test_knot_hours_sets_the_number_of_columns():
    t = np.arange(721) * DT  # 1 d
    assert sippy.spline_basis(t, 1.0, fit_mean=False).vectors.shape[1] == 4 + 3
    assert sippy.spline_basis(t, 1.0, knot_hours=12.0, fit_mean=False).vectors.shape[1] == 2 + 3


def test_combine_bases_leaves_existing_columns_unchanged():
    t = _gapped_times()
    vectors = np.random.default_rng(3).standard_normal((t.size, 2))
    sp = sippy.spline_basis(t, 100.0)
    A, lam = sippy.combine_bases(vectors, [4.0, np.inf], sp)
    np.testing.assert_array_equal(A[:, :2], vectors)
    np.testing.assert_array_equal(A[:, 2:], sp.vectors)
    np.testing.assert_array_equal(lam[:2], [4.0, np.inf])
    assert np.all(np.isinf(lam[2:]))


@pytest.mark.parametrize("short", [
    np.arange(5) * DT,               # too few cadences
    np.arange(8) * 0.14,             # more spline columns than half the cadences
    np.zeros(20),                    # no time span
])
def test_short_segment_raises(short):
    long = np.arange(1000) * DT
    t = np.concatenate([long, long[-1] + 1.0 + short])
    with pytest.raises(ValueError, match="segment 1 .*too short"):
        sippy.spline_basis(t, 1.0)


@pytest.mark.parametrize("knot_hours", [0.0, -1.0, np.nan])
def test_bad_knot_spacing_raises(knot_hours):
    with pytest.raises(ValueError, match="knot_hours"):
        sippy.spline_basis(np.arange(100) * DT, 1.0, knot_hours=knot_hours)
