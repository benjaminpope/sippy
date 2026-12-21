# sippy (placeholder name; FIRST VERSION; local only, no remote)

A periodogram that analytically marginalises over a common-mode systematics basis, for
photometry of very bright stars (halo photometry) where the light curve cannot be detrended
safely before the frequency analysis. **The product is the periodogram, not a corrected light
curve.** The basis comes from quiet, unsaturated stars on the same CCD; there is no smooth dictionary.

## Maths

Data `y` (N,), noise `C = diag(sigma^2)`. Model `y = H(nu) a + A w + n`, with
`H = [cos 2 pi nu t, sin 2 pi nu t]`, basis `A` (N, K), `w ~ N(0, Lambda)`, `n ~ N(0, C)`.
With `fit_mean=True` a constant column is always among the nuisance terms, with an infinite-variance
(flat) prior. `K_cov = C + A Lambda A^T`. Woodbury: `B = Lambda^-1 + A^T C^-1 A` (entries of
`Lambda^-1` are 0 for flat columns), factored once by Cholesky; per frequency
`G = H^T K^-1 H` (2x2), `g = H^T K^-1 y`, `a_hat = G^-1 g`, `S = G^-1`,
`z = a_hat^T G a_hat` (Delta chi^2, 2 dof under a correct null), amplitude `= hypot(a_hat)`.
Evaluated with jax (x64), vectorised over frequency in chunks.

Two limits:
* `Lambda=None`: flat priors on every column. This is the Angus, Foreman-Mackey & Johnson (2016,
  arXiv:1505.07105) limit (joint least squares with the basis).
* finite `Lambda` (diagonal vector, or full matrix): the Gaussian-prior marginalisation of Luger et
  al. (2017). `lambda_from_coefficients` sets a diagonal Lambda from an ensemble of coefficient
  vectors by robust scatter. No basis and flat mean gives the floating-mean (generalised) Lomb-Scargle.

**Leverage** `eta(nu) = det G / det G0`, where `G0` is the same 2x2 block with only the constant
marginalised. `0 < eta <= 1`; it is the fraction of the sinusoid's information that survives
marginalisation at that frequency (1 = no sensitivity cost; near 0 = the basis can absorb a
sinusoid there, so a non-detection means little). It is reported with every spectrum.

Null calibration: `calibrate_null` passes simulated noise (white by default, or a user sampler)
through the same operator, giving the empirical distribution of `z` (false-alarm levels) and a
power-density convention `psd_scale` (`N dt / 2`, the white-noise one-sided density). This is a
convention, **not Parseval**: the operator is not unitary; `noise_amp2()` gives the actual floor.
`systematics_curve` gives the posterior-mean systematics `A w_hat` at zero signal, for plotting only.

## Basis builder (minimal)

* `load_spoc_cbvs(path, ...)`: TESS SPOC CBV FITS (SingleScale / MultiScale / Spike) onto a cadence grid.
* `build_basis(flux, mask, k)`: Huber-weighted EM-PCA with missing cadences on an (n_star, n_cad) matrix.
* `screen_variables(...)`: iterative screen (Lomb-Scargle peak S/N, excess scatter against the ensemble
  trend, high-band excess), after removing a few common modes each pass.
* `choose_k(...)`: K by cross-validation over held-out stars, 1-SE rule.

* `build_basis_from_k2sc(stars, k, input)`: the same from per-star k2sc outputs (next section).

## Default input: the k2sc position-corrected flux

`build_basis(flux, mask, k)` takes any (n_star, n_cad) matrix and is unchanged. The documented entry
point for real data is `build_basis_from_k2sc(stars, k=8, input="k2sc_corrected")`, which takes one
`K2scStar` per ensemble star (cadence number, time, flux, the k2sc position component `tr_position`,
the k2sc time-trend component `tr_time`, quality), aligns the stars by cadence number (stars may have
dropped different cadences), and builds the basis from relative flux. `input` is:

* `"k2sc_corrected"` (**default**): flux minus the position component (its median removed); the time
  trend is kept.
* `"k2sc_trend"`: the k2sc time-trend component alone, offered for slow trends.
* `"raw"`: the SAP flux as given, no k2sc component. SPOC CBVs (`load_spoc_cbvs`) remain an alternative basis.

Why the default: on the one field tested (TESS sector 20, camera 1 CCD 4; 25 held-out stars whose own k2sc
position correction was applied; 8 vectors), the held-out residual relative to no correction, at
1 d / 85 muHz / 1000 muHz (lower is better), was

| basis input | 1 d | 85 muHz | 1000 muHz |
|---|---|---|---|
| k2sc position-corrected flux | 0.38 | 0.63 | 0.85 |
| k2sc time trend | 0.31 | 0.97 | 0.99 |
| raw SAP | 0.48 | 0.73 | 0.86 |
| SPOC single-scale CBVs | 0.35 | 0.80 | 0.86 |

The corrected flux is best at 85 and 1000 muHz and third at 1 d, where the time trend and SPOC are
lower. This is one field and one test: it is the evidence for a default, not a general result. The
table in the next section is an earlier scoping on the same field with a different target and vector
counts, where the k2sc bases did not beat raw SAP; the two are not directly comparable.

k2sc is **not a dependency** and is imported lazily by `run_k2sc` only. k2sc v2 (branch `v2-dev`) needs
about 17 GB and a minute per star, so it cannot run in CI or on a laptop's quick tier; give it TESS
`POS_CORR1` / `POS_CORR2` as its position inputs `x`, `y` (not per-star centroids). The tests build
synthetic components and never call k2sc, so **the real k2sc call is untested**.

Missing data follow the package convention: non-finite cadences (or quality != 0) are missing for that
star only and get zero weight; `K2scBasis.frac_valid` reports each star's coverage (use `screen_variables`
or your own cut). A star with no valid cadence at all raises `ValueError`. Grid cadences no star has are NaN
in `K2scBasis.vectors`, as `load_spoc_cbvs` does for gaps, so `valid_cadences` drops them. `K2scStar.success`
records k2sc's GP convergence flag; unconverged stars trigger a warning and are kept (`K2scBasis.converged`).

## Earlier scoping result (TESS Sector 20, camera 1, CCD 4)

170 stars of Tmag 8.5-11.5 (138 quiet after screening; 25 held out). Held-out residual scatter
relative to no correction, at 1 h / 1 d / 85 muHz / 1000 muHz (lower is better):

| basis | 1 h | 1 d | 85 muHz | 1000 muHz |
|---|---|---|---|---|
| k2sc time trend (K=8) | 0.29 | 0.19 | 0.72 | 0.92 |
| k2sc position-corrected flux (K=14) | 0.26 | 0.17 | 0.58 | 1.01 |
| raw-SAP ensemble (K=15) | 0.24 | 0.15 | 0.35 | 0.77 |
| SPOC single-scale CBVs (8) | 0.25 | 0.18 | 0.72 | 0.78 |
| SPOC multi-scale + spike (14) | 0.25 | 0.14 | 0.61 | 0.68 |

The k2sc-derived bases did not beat the raw-SAP or SPOC bases there. Caveats: the test stars' own SAP
flux was the target, and k2sc was fed the spacecraft pointing proxy POS_CORR rather than per-star
centroids. Sinusoid leverage was >= 0.97 above 20 muHz for every basis and fell toward 0 below ~1 muHz.

## Ramps after data gaps

After a downlink or safe-mode gap, space-telescope light curves often jump and relax roughly
exponentially over about a day. `ramp_basis(t, sigma, ...)` builds a deterministic basis of
segment-anchored decaying exponentials and per-segment step offsets from timestamps `t` (in days)
and per-cadence or scalar `sigma`, paired with ridge prior variances `Lambda` scaled to
`1 / (l2 * sum(1 / sigma**2))`. Because `t` is in days throughout `sippy.ramps`, `freqs` passed to
`sippy.periodogram` must be in **cycles per day** (or converted consistently by the caller). The
ramp basis is always marginalised jointly inside `sippy.periodogram` (alone or stacked onto an
ensemble/CBV basis via `combine_bases`), never subtracted from the light curve beforehand.

This functionality is exploratory: the preset time constants (`DWARF_TAUS`, `GIANT_TAUS`), gap
threshold, and ridge strengths (`l2_exp`, `l2_offset`) are defaults chosen on a handful of stars
and are not tuned for the user's data.

```python
import numpy as np
import sippy

t = np.r_[np.arange(1500), 2000 + np.arange(1500)] / 720.0   # two runs in days, one gap
sigma = np.full(t.size, 100.0)
y = 300.0 * np.cos(2 * np.pi * 12.0 * t) + np.random.default_rng(0).normal(0.0, sigma)

rb = sippy.ramp_basis(t, sigma, taus=sippy.DWARF_TAUS, fit_mean=True)
A, lam = sippy.combine_bases(None, None, rb)   # pass (cbv_vectors, None, rb) for co-trending vectors
pg = sippy.periodogram(t, y, sigma, np.linspace(0.5, 100.0, 2000), basis=A, Lambda=lam, fit_mean=True)
```

## Smoothing basis vectors

Co-trending vectors carry cadence-to-cadence noise of their own. On very bright stars with large
slow systematics, large fitted coefficients inject that noise across every frequency. `smooth_basis`
is an opt-in helper that applies a Savitzky-Golay low-pass filter (`polyorder=2`, `mode="interp"`,
default `window_hours=3.0`) independently within each gap-free segment (via `split_segments`, with
`t` in days). Nothing calls it by default. By default (`standardise=False`), the smoothed vectors
keep the scale of the input so prior variances (`Lambda`) fitted for the unsmoothed basis remain
appropriate; with `standardise=True`, each column is rescaled and any `Lambda` must be refitted on
the rescaled basis.

With the default 3-hour window, the smoothed vectors keep only variations slower than about 3 hours
(frequencies below roughly 90 microhertz), so they no longer model, or absorb, anything faster. In
a test on 56 light curves of bright stars, smoothing removed the raised white-noise level that raw
vectors caused, and reduced the joint fit's sensitivity only at the lowest frequencies (median
leverage at 2 microhertz 0.48 against 0.68 with raw vectors), with no measurable cost above a few
tens of microhertz.

```python
import numpy as np
import sippy

t = np.arange(5000) / 720.0                                  # days
smooth = sippy.smooth_basis(t, cbv_vectors, window_hours=3.0, gap=0.15)
pg = sippy.periodogram(t, y, sigma, freqs, basis=smooth, Lambda=lam, fit_mean=True)
```

## Not in this first version

No multi-sector stitching, no GP noise model (white `sigma` only), no entropy cleaning or ARD.
Cadences with non-finite data or basis values must be dropped by the caller (`valid_cadences`).
Frequencies equal to a frequency in the basis make `G` singular (leverage 0).

## Development

`uv venv --python 3.12 .venv && uv pip install -e '.[test]'`, then `pytest -q` (about 10 s, all synthetic).
CI runs the same on Python 3.12 with CPU-only JAX and no k2sc.
