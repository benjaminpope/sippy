import numpy as np
import pytest
from scipy.signal import savgol_filter

import sippy

DT = 1.0 / 720.0  # 2-minute cadence in days


def test_shape_and_input_untouched():
    rng = np.random.default_rng(42)
    n = 600
    t = np.arange(n) * DT

    v2d = rng.normal(size=(n, 3))
    v2d_before = v2d.copy()
    out2d = sippy.smooth_basis(t, v2d)
    assert out2d.shape == (n, 3)
    assert np.array_equal(v2d, v2d_before)

    v1d = rng.normal(size=n)
    v1d_before = v1d.copy()
    out1d = sippy.smooth_basis(t, v1d)
    assert out1d.shape == (n,)
    assert np.array_equal(v1d, v1d_before)


def test_reduces_high_frequency_noise_keeps_slow_signal():
    rng = np.random.default_rng(0)
    n = 10 * 720  # 10 days at 1/720 d cadence
    t = np.arange(n) * DT
    signal = np.sin(2.0 * np.pi * t / 2.0)
    v = signal + 0.3 * rng.normal(size=n)

    out = sippy.smooth_basis(t, v, standardise=False)
    assert np.std(np.diff(out)) < 0.10 * np.std(np.diff(v))
    # Quadratic Savitzky-Golay of length 91 has interior white-noise variance factor 0.02473,
    # giving expected interior RMS 0.3 * sqrt(0.02473) = 0.0472; a bound of 0.06 allows for the
    # interpolated end segments and seed-to-seed variation (a no-op filter would give 0.3).
    rms = float(np.sqrt(np.mean((out - signal) ** 2)))
    assert rms < 0.06
    rms_interior = float(np.sqrt(np.mean((out[45:-45] - signal[45:-45]) ** 2)))
    assert 0.040 <= rms_interior <= 0.055


def test_segments_filtered_separately():
    r0 = np.arange(500) * DT
    r1 = r0[-1] + 1.0 + np.arange(500) * DT
    t = np.concatenate([r0, r1])
    v = np.concatenate([np.zeros(500), np.full(500, 10.0)])

    out_split = sippy.smooth_basis(t, v, standardise=False)
    np.testing.assert_allclose(out_split, v, atol=1e-9)

    out_merged = sippy.smooth_basis(t, v, gap=5.0, standardise=False)
    assert abs(out_merged[499] - v[499]) > 1.0
    assert abs(out_merged[500] - v[500]) > 1.0


def test_short_segment_left_unchanged():
    r0 = np.arange(300) * DT
    r1 = r0[-1] + 1.0 + np.arange(2) * DT
    r2 = r1[-1] + 1.0 + np.arange(300) * DT
    t = np.concatenate([r0, r1, r2])

    rng = np.random.default_rng(7)
    v = rng.normal(size=t.size)
    v[300:302] = np.array([12.5, -7.25])

    out = sippy.smooth_basis(t, v, standardise=False)
    np.testing.assert_array_equal(out[300:302], v[300:302])


def test_window_rounding():
    n = 1000
    t = np.arange(n) * DT
    impulse = np.zeros(n)
    impulse[n // 2] = 1.0

    out = sippy.smooth_basis(t, impulse, window_hours=3.0, standardise=False)
    nonzero = np.abs(out) > 1e-12
    assert int(np.sum(nonzero)) == 91
    np.testing.assert_allclose(out[~nonzero], 0.0, atol=1e-12)


def test_standardise():
    rng = np.random.default_rng(11)
    n = 1000
    t = np.arange(n) * DT

    # Default (standardise=False) preserves scale of a noise-free constant-plus-slow-sinusoid column
    clean = 5.0 + 3.0 * np.sin(2.0 * np.pi * t / 1.5)
    out_default = sippy.smooth_basis(t, clean)
    np.testing.assert_allclose(
        float(np.std(out_default, ddof=0)),
        float(np.std(clean, ddof=0)),
        rtol=0.01,
    )

    v = np.column_stack([
        3.0 * np.sin(2.0 * np.pi * t / 1.5) + 5.0 + 0.2 * rng.normal(size=n),
        -2.0 * np.cos(2.0 * np.pi * t / 0.8) - 10.0 + 0.5 * rng.normal(size=n),
        np.full(n, 7.5),
    ])

    out = sippy.smooth_basis(t, v, standardise=True)
    for j in (0, 1):
        assert abs(float(np.mean(out[:, j]))) < 1e-12
        np.testing.assert_allclose(float(np.std(out[:, j], ddof=0)), 1.0, rtol=1e-12)
    np.testing.assert_array_equal(out[:, 2], np.zeros(n))


def test_validation():
    rng = np.random.default_rng(21)
    n = 300
    t = np.arange(n) * DT
    v = rng.normal(size=(n, 2))

    # t not sorted
    t_unsorted = t.copy()
    t_unsorted[10], t_unsorted[11] = t_unsorted[11], t_unsorted[10]
    with pytest.raises(ValueError):
        sippy.smooth_basis(t_unsorted, v)

    # non-finite t
    for bad_val in (np.nan, np.inf, -np.inf):
        t_bad = t.copy()
        t_bad[5] = bad_val
        with pytest.raises(ValueError):
            sippy.smooth_basis(t_bad, v)

    # non-finite vectors
    for bad_val in (np.nan, np.inf, -np.inf):
        v_bad = v.copy()
        v_bad[5, 0] = bad_val
        with pytest.raises(ValueError):
            sippy.smooth_basis(t, v_bad)

    # mismatched lengths
    with pytest.raises(ValueError):
        sippy.smooth_basis(t, v[:-1])
    with pytest.raises(ValueError):
        sippy.smooth_basis(t, v[:-1, 0])

    # invalid window_hours
    for bad_wh in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            sippy.smooth_basis(t, v, window_hours=bad_wh)

    # invalid gap
    for bad_gap in (0.0, -0.1, np.nan, np.inf):
        with pytest.raises(ValueError):
            sippy.smooth_basis(t, v, gap=bad_gap)

    # invalid polyorder
    with pytest.raises(ValueError):
        sippy.smooth_basis(t, v, polyorder=-1)

    # window_hours too short for polyorder (2 cadences <= polyorder=2)
    with pytest.raises(ValueError, match="window_hours"):
        sippy.smooth_basis(t, v, window_hours=0.05)


def test_matches_reference_formula():
    rng = np.random.default_rng(99)
    n = 2000
    t = np.arange(n) * DT
    col = rng.normal(size=n)

    out = sippy.smooth_basis(t, col, window_hours=3.0, polyorder=2, standardise=False)
    ref = savgol_filter(col, 91, 2, mode="interp")
    np.testing.assert_allclose(out, ref, atol=1e-12)
