"""Tests for the k2sc-input path. k2sc itself is never imported or run: stars are synthetic."""
import sys

import numpy as np
import pytest
from scipy.linalg import subspace_angles

import sippy as cp
from sippy import k2sc_inputs as ki

NT, M = 500, 40


def _rel(comp, flux, valid):
    r = comp / np.median(flux[valid])
    return np.where(valid, r - np.median(r[valid]), np.nan)


@pytest.fixture(scope="module")
def world():
    """Shared systematic + position-dependent term (not shared across stars in sign/size) + per-star
    slow trend + white noise, as flux-unit components like k2sc's tr_time / tr_position."""
    rng = np.random.default_rng(5)
    cad = np.arange(1000, 1000 + NT)
    t = cad * 0.02
    shared = np.sin(2 * np.pi * t / 3.1) + 0.5 * np.cos(2 * np.pi * t / 1.3)
    pos_signal = np.sign(np.sin(2 * np.pi * t / 0.9)) * 1.5 + 0.8 * np.sin(2 * np.pi * t / 5.7)
    stars = []
    for i in range(M):
        base = 1000.0 * rng.uniform(0.5, 2.0)
        load = rng.normal(1.0, 0.4)
        pload = rng.normal(0.0, 1.0)
        slow = 0.2 * rng.standard_normal() * (t - t.mean()) / t.std()
        pos = 3.0 + 5.0 * pload * pos_signal          # offset 3.0 must be removed by the median
        tt = base * (1 + 0.01 * (load * shared + slow))
        pos = base * 0.01 * pos
        flux = tt + pos - base * 0.03 + 0.1 * base * 0.01 * rng.standard_normal(NT)
        stars.append(dict(cad=cad.copy(), t=t.copy(), flux=flux, pos=pos, tt=tt, q=np.zeros(NT, int)))
    return dict(stars=stars, cad=cad, t=t, shared=shared, pos_signal=pos_signal)


def _make(world, idx=None):
    return [ki.K2scStar(d["cad"], d["t"], d["flux"], d["pos"], d["tt"], d["q"])
            for d in (world["stars"] if idx is None else [world["stars"][i] for i in idx])]


@pytest.mark.parametrize("input", ["k2sc_corrected", "k2sc_trend", "raw"])
def test_input_selects_right_combination(world, input):
    mat, grid, t = ki.ensemble_matrix(_make(world), input)
    np.testing.assert_array_equal(grid, world["cad"])
    np.testing.assert_allclose(t, world["t"])
    for i, d in enumerate(world["stars"]):
        ok = np.ones(NT, bool)
        comp = {"raw": d["flux"], "k2sc_trend": d["tt"],
                "k2sc_corrected": d["flux"] - (d["pos"] - np.median(d["pos"]))}[input]
        np.testing.assert_allclose(mat[i], _rel(comp, d["flux"], ok), atol=1e-12)


def test_default_is_k2sc_corrected(world):
    r = cp.build_basis_from_k2sc(_make(world), k=2)
    assert r.input == "k2sc_corrected"
    mat, _, _ = ki.ensemble_matrix(_make(world), "k2sc_corrected")
    np.testing.assert_array_equal(r.matrix, mat)


def test_corrected_input_removes_position_term_from_basis(world):
    # k=1: the raw ensemble's leading vector is the (larger) position signal, the corrected one is
    # the shared systematic.
    sh = world["shared"][:, None]
    pos = world["pos_signal"][:, None]
    corr = cp.build_basis_from_k2sc(_make(world), k=1)
    raw = cp.build_basis_from_k2sc(_make(world), k=1, input="raw")
    assert subspace_angles(corr.vectors, sh).max() < np.deg2rad(25)
    assert subspace_angles(corr.vectors, pos).min() > np.deg2rad(50)
    assert subspace_angles(raw.vectors, pos).max() < np.deg2rad(25)


def test_alignment_by_cadence_number_with_different_drops(world):
    rng = np.random.default_rng(2)
    full = ki.ensemble_matrix(_make(world), "k2sc_corrected")[0]
    stars = []
    kept = []
    for d in world["stars"]:
        keep = np.sort(rng.choice(NT, NT - 40, replace=False))
        kept.append(keep)
        stars.append(ki.K2scStar(d["cad"][keep], d["t"][keep], d["flux"][keep], d["pos"][keep],
                                 d["tt"][keep], d["q"][keep]))
    mat, grid, t = ki.ensemble_matrix(stars, "k2sc_corrected")
    # union grid recovers (nearly) every cadence; each star is NaN exactly where it dropped cadences
    assert grid.size <= NT and np.all(np.diff(grid) > 0)
    col = np.searchsorted(world["cad"], grid)
    for i, keep in enumerate(kept):
        present = np.isin(grid, world["cad"][keep])
        assert np.array_equal(np.isfinite(mat[i]), present)
        # values equal the same star's own relative flux at those cadences (alignment, not position)
        own = ki._star_relative_flux(stars[i], "k2sc_corrected")
        np.testing.assert_allclose(mat[i][present], own, atol=1e-12)
    # time is filled from the stars that have the cadence
    np.testing.assert_allclose(t[np.isfinite(t)], world["t"][col][np.isfinite(t)])
    # explicit grid: cadences outside it are ignored
    sub = world["cad"][100:200]
    m2, g2, _ = ki.ensemble_matrix(stars, "k2sc_corrected", cadenceno=sub)
    assert m2.shape == (M, 100) and np.array_equal(g2, sub)
    # star 0 dropped cadences, so its values on the grid are its own rel. flux where present
    np.testing.assert_allclose(m2[0][np.isfinite(m2[0])],
                               ki._star_relative_flux(stars[0], "k2sc_corrected")[np.isin(stars[0].cadenceno, sub)],
                               atol=1e-12)
    del full


def test_nan_cadences_are_missing_for_that_star_only(world):
    stars = _make(world)
    bad = np.array([5, 6, 7, 200])
    stars[3].flux = stars[3].flux.copy(); stars[3].flux[bad] = np.nan
    stars[4].position = stars[4].position.copy(); stars[4].position[bad + 1] = np.nan
    stars[5].time_trend = stars[5].time_trend.copy(); stars[5].time_trend[bad + 2] = np.nan
    stars[6].quality = stars[6].quality.copy(); stars[6].quality[bad + 3] = 1
    m_c, _, _ = ki.ensemble_matrix(stars, "k2sc_corrected")
    m_t, _, _ = ki.ensemble_matrix(stars, "k2sc_trend")
    assert np.array_equal(np.flatnonzero(np.isnan(m_c[3])), bad)
    assert np.array_equal(np.flatnonzero(np.isnan(m_c[4])), bad + 1)
    assert np.array_equal(np.flatnonzero(np.isnan(m_c[6])), bad + 3)
    assert np.isfinite(m_c[5]).all()                    # time trend not used by this input
    assert np.array_equal(np.flatnonzero(np.isnan(m_t[5])), bad + 2)
    assert np.isfinite(m_t[4]).all()                    # position not used by this input
    clean = {i for i in range(M)} - {3, 4, 6}
    assert all(np.isfinite(m_c[i]).all() for i in clean)
    # as elsewhere in the package: the star stays in the ensemble, NaN cadences get zero weight,
    # and the result is finite
    r = cp.build_basis_from_k2sc(stars, k=2)
    assert np.isfinite(r.vectors).all() and np.isfinite(r.basis.coefficients).all()
    assert r.basis.coefficients.shape == (M, 2)
    assert r.frac_valid[3] == pytest.approx(1 - 4 / NT) and r.frac_valid[0] == 1.0
    # and agrees with calling build_basis on the matrix directly
    direct = cp.build_basis(r.matrix, None, k=2)
    np.testing.assert_allclose(r.vectors, direct.vectors)


def test_fully_missing_star_raises_naming_it(world):
    # build_basis cannot fit an all-missing row (SVD fails), so the k2sc entry point says which star
    stars = _make(world)
    stars[2].flux = np.full(NT, np.nan)
    assert np.isnan(ki.ensemble_matrix(stars, "raw")[0][2]).all()
    with pytest.raises(ValueError, match=r"stars \[2\] have no valid cadence"):
        cp.build_basis_from_k2sc(stars, k=2)


def test_validation_errors(world):
    stars = _make(world)
    with pytest.raises(ValueError, match="input must be"):
        cp.build_basis_from_k2sc(stars, input="spoc")
    no_pos = [ki.K2scStar(d["cad"], d["t"], d["flux"], time_trend=d["tt"]) for d in world["stars"]]
    with pytest.raises(ValueError, match="needs position"):
        ki.ensemble_matrix(no_pos, "k2sc_corrected")
    ki.ensemble_matrix(no_pos, "k2sc_trend")             # fine: position not needed
    with pytest.raises(ValueError, match="duplicates"):
        ki.K2scStar([1, 1, 2], [0, 0, 1], [1, 1, 1.0])
    with pytest.raises(ValueError, match="same shape"):
        ki.K2scStar([1, 2, 3], [0, 1], [1, 1, 1.0])
    with pytest.raises(ValueError, match="at least one"):
        ki.ensemble_matrix([], "raw")


def test_lazy_import_fails_clearly_when_k2sc_absent(monkeypatch):
    monkeypatch.setitem(sys.modules, "k2sc", None)       # makes `import k2sc` raise ImportError
    assert not ki.k2sc_available()
    t = np.arange(10.0)
    with pytest.raises(ImportError, match="k2sc is not installed"):
        cp.run_k2sc(t, np.ones(10), np.zeros(10), np.zeros(10))
    with pytest.raises(ImportError, match="k2sc is not installed"):
        ki.k2sc_relative_flux(t, np.ones(10), np.zeros(10), np.zeros(10), np.zeros(10), kind="position_corrected")
    # the raw path needs no k2sc
    out = ki.k2sc_relative_flux(t, 1 + 0.01 * t, None, None, np.zeros(10), kind="sap")
    assert abs(np.nanmedian(out)) < 1e-12
    with pytest.raises(ValueError, match="kind must be"):
        ki.k2sc_relative_flux(t, np.ones(10), None, None, np.zeros(10), kind="nope")


def _stub_k2sc(monkeypatch, success):
    """Mimic k2sc v2-dev's layout: the package does NOT expose detrend_array, k2sc.pipeline does."""
    import types
    pkg = types.ModuleType("k2sc")
    pipe = types.ModuleType("k2sc.pipeline")
    calls = {}

    def detrend_array(time, flux, *, x=None, y=None, quality=None, mission=None, splits=None, **kw):
        calls.update(x=x, y=y, mission=mission, splits=splits)
        return types.SimpleNamespace(tr_position=0.01 * flux, tr_time=0.99 * flux, success=success)

    pipe.detrend_array = detrend_array
    pkg.pipeline = pipe
    monkeypatch.setitem(sys.modules, "k2sc", pkg)
    monkeypatch.setitem(sys.modules, "k2sc.pipeline", pipe)
    assert not hasattr(pkg, "detrend_array")
    return calls


@pytest.mark.parametrize("success", [True, False])
def test_run_k2sc_uses_pipeline_and_records_success(monkeypatch, world, success):
    calls = _stub_k2sc(monkeypatch, success)
    d = world["stars"][0]
    star = cp.run_k2sc(d["t"], d["flux"], d["pos"], d["tt"], cadenceno=d["cad"])
    assert star.success is success and calls["mission"] == "TESS"
    np.testing.assert_allclose(star.position, 0.01 * d["flux"])
    np.testing.assert_allclose(star.time_trend, 0.99 * d["flux"])
    stars = _make(world)
    stars[1].success = success
    if success:
        r = cp.build_basis_from_k2sc(stars, k=2)
        assert r.converged.all()
    else:
        with pytest.warns(UserWarning, match=r"stars \[1\]"):
            r = cp.build_basis_from_k2sc(stars, k=2)
        assert not r.converged[1] and r.converged.sum() == M - 1   # kept, not excluded
        assert np.isfinite(r.vectors).all()


def test_cadences_with_no_valid_star_are_nan_in_vectors(world):
    stars = _make(world)
    for s in stars:                      # spacecraft-wide flag, as a momentum dump
        s.quality = s.quality.copy()
        s.quality[[50, 51]] = 1
    r = cp.build_basis_from_k2sc(stars, k=3)
    assert np.isnan(r.vectors[[50, 51]]).all()
    keep = np.setdiff1d(np.arange(NT), [50, 51])
    assert np.isfinite(r.vectors[keep]).all()
    np.testing.assert_allclose(r.vectors[keep].T @ r.vectors[keep], np.eye(3), atol=1e-8)
    assert np.isfinite(r.time).all()     # times still known, so screen_variables(r.time, r.matrix) works
    sc = cp.screen_variables(r.time, r.matrix, n_modes=2, hf_band_uhz=None)
    assert sc.flagged.shape == (M,)
    # an explicit-grid cadence no star has: also NaN (and NaN time)
    r2 = cp.build_basis_from_k2sc(_make(world), k=2, cadenceno=np.r_[world["cad"][:100], 10**6])
    assert np.isnan(r2.vectors[-1]).all() and np.isnan(r2.time[-1]) and np.isfinite(r2.vectors[:-1]).all()


def test_nan_time_makes_cadence_invalid(world):
    stars = _make(world)
    stars[0].time = stars[0].time.copy(); stars[0].time[10] = np.nan
    m, _, t = ki.ensemble_matrix(stars, "raw")
    assert np.isnan(m[0, 10]) and np.isfinite(m[1, 10]) and np.isfinite(t[10])


def test_cadenceno_and_baseline_validation(world):
    with pytest.raises(ValueError, match="finite"):
        ki.K2scStar([1.0, np.nan, 3.0], [0, 1, 2], [1, 1, 1.0])
    stars = _make(world)
    for bad in ([], [[1, 2], [3, 4]], [1.0, np.nan], [3, 2, 1]):
        with pytest.raises(ValueError, match="cadenceno grid"):
            ki.ensemble_matrix(stars, "raw", cadenceno=bad)
    neg = ki.K2scStar(world["cad"], world["t"], -np.ones(NT))
    with pytest.raises(ValueError, match="must be positive"):
        ki.ensemble_matrix([neg], "raw")
