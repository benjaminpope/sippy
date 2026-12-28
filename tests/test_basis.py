import warnings

import numpy as np
import pytest
from astropy.io import fits
from scipy.linalg import subspace_angles

import sippy as cp


@pytest.fixture(scope="module")
def ensemble():
    rng = np.random.default_rng(11)
    nt, m = 600, 60
    t = np.arange(nt) * 0.02
    modes = np.column_stack([np.sin(2 * np.pi * t / 6.0), np.cumsum(rng.standard_normal(nt)) * 0.15,
                             np.cos(2 * np.pi * t / 2.3 + 0.4)])
    modes -= modes.mean(0)
    load = rng.standard_normal((m, 3))
    x = load @ modes.T + rng.standard_normal((m, nt)) * 0.5
    x[3] += 6.0 * np.sin(2 * np.pi * t / 1.7)           # strongly variable star (periodic)
    x[17] += rng.standard_normal(nt) * 3.0              # strongly variable star (excess scatter)
    mask = rng.uniform(size=x.shape) > 0.1              # 10% missing
    return dict(t=t, x=x, mask=mask, modes=modes)


def test_build_basis_recovers_subspace_and_screen_flags(ensemble):
    t, x, mask = ensemble["t"], ensemble["x"], ensemble["mask"]
    sc = cp.screen_variables(t, x, mask, n_modes=3, hf_band_uhz=None)
    assert sc.flagged[3] and sc.flagged[17], sc.reasons[3] + " | " + sc.reasons[17]
    assert sc.flagged.sum() <= 5  # few false positives
    b = cp.build_basis(x[sc.survivors], mask[sc.survivors], k=3)
    ang = subspace_angles(b.vectors, ensemble["modes"])
    assert np.max(ang) < np.deg2rad(10)
    # basis from everything (variables included) is still close thanks to the Huber weights
    b2 = cp.build_basis(x, mask, k=3)
    assert np.max(subspace_angles(b2.vectors, ensemble["modes"])) < np.deg2rad(20)
    assert b.vectors.shape == (600, 3) and b.coefficients.shape[1] == 3


def test_choose_k(ensemble):
    sc = cp.screen_variables(ensemble["t"], ensemble["x"], ensemble["mask"], n_modes=3, hf_band_uhz=None)
    r = cp.choose_k(ensemble["x"][sc.survivors], ensemble["mask"][sc.survivors], k_max=8)
    assert abs(r.k - 3) <= 1, (r.k, r.rel_mse)


def test_fit_coefficients(ensemble):
    b = cp.build_basis(ensemble["x"], ensemble["mask"], k=3)
    y = b.vectors @ np.array([1.0, -2.0, 0.5]) + 3.0
    np.testing.assert_allclose(cp.fit_coefficients(b.vectors, y), [1.0, -2.0, 0.5], atol=1e-8)


def test_spoc_loader_synthetic():
    cad = np.arange(100, 110)
    cols = [fits.Column(name="CADENCENO", format="J", array=cad),
            fits.Column(name="TIME", format="D", array=cad * 0.001),
            fits.Column(name="GAP", format="L", array=np.isin(cad, [104])),
            fits.Column(name="VECTOR_1", format="D", array=np.arange(10.0)),
            fits.Column(name="VECTOR_2", format="D", array=np.arange(10.0) ** 2)]
    h = fits.BinTableHDU.from_columns(cols, name="CBV.SINGLE-SCALE.CAM1.CCD4")
    h.header["CBV_TYPE"] = "SingleScale"
    hl = fits.HDUList([fits.PrimaryHDU(), h])
    out = cp.load_spoc_cbvs(hl, cadenceno=np.array([100, 101, 104, 999]), n_components=2)
    assert out.shape == (4, 2)
    np.testing.assert_allclose(out[:2, 1], [0.0, 1.0])
    assert np.all(np.isnan(out[2])) and np.all(np.isnan(out[3]))


def _cbv_file(cad, spacecraft_time):
    """A made-up CBV file whose one vector holds the row number."""
    cols = [fits.Column(name="CADENCENO", format="J", array=cad),
            fits.Column(name="TIME", format="D", array=spacecraft_time),
            fits.Column(name="VECTOR_1", format="D", array=np.arange(float(cad.size)))]
    h = fits.BinTableHDU.from_columns(cols, name="CBV.SINGLE-SCALE.CAM1.CCD4")
    h.header["CBV_TYPE"] = "SingleScale"
    return fits.HDUList([fits.PrimaryHDU(), h])


def test_spoc_loader_matches_by_cadence_number_across_the_two_clocks():
    cad = np.arange(100, 130)
    spacecraft = 1325.0 + (cad - 100) * 120.0 / 86400.0
    barycentric = spacecraft + 272.0 / 86400.0            # the light curve's clock
    hl = _cbv_file(cad, spacecraft)
    rows = np.arange(5, 25)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                    # matching by cadence number does not warn
        out = cp.load_spoc_cbvs(hl, cadenceno=cad[rows], n_components=1)
        both = cp.load_spoc_cbvs(hl, cadenceno=cad[rows], time_btjd=barycentric[rows], n_components=1)
    np.testing.assert_array_equal(out[:, 0], rows)
    np.testing.assert_array_equal(both[:, 0], rows)


def test_spoc_loader_warns_when_matching_by_time_alone():
    cad = np.arange(100, 130)
    spacecraft = 1325.0 + (cad - 100) * 120.0 / 86400.0
    barycentric = spacecraft + 272.0 / 86400.0
    hl = _cbv_file(cad, spacecraft)
    with pytest.warns(UserWarning, match="cadenceno"):
        out = cp.load_spoc_cbvs(hl, time_btjd=barycentric[5:25], n_components=1)
    np.testing.assert_array_equal(out[:, 0], np.arange(5, 25) + 2)     # two cadences late


def test_k2sc_wrapper_import_guard():
    from sippy import k2sc_inputs as ki
    rel = ki.relative_flux(np.array([2.0, 2.2, 1.8]), np.array([2.0, 2.0, 2.0]), np.array([True, True, False]))
    assert np.isnan(rel[2]) and abs(np.nanmedian(rel)) < 1e-12
    if not ki.k2sc_available():
        with pytest.raises(ImportError):
            ki.k2sc_relative_flux(np.arange(3.0), np.ones(3), np.zeros(3), np.zeros(3), np.zeros(3))
