<!-- AUTO-GENERATED FROM README.md by docs/scripts/sync_docs.py. Edit README.md, not this file. -->
# sippy

sippy computes the periodogram of a light curve while fitting a basis of systematics at the same
time as each test sinusoid. At every frequency the sinusoid, a constant and the nuisance terms
(trends shared with other stars on the CCD, ramps after data gaps) are fitted together, and the
nuisance terms are marginalised analytically. Nothing is subtracted from the light curve first, so
a systematics fit cannot remove real signal unless the two are indistinguishable, and sippy reports
at every frequency how much sensitivity was lost to the basis. **The product is the periodogram,
not a corrected light curve.**

It was written for halo photometry of very bright TESS stars, whose light curves cannot be safely
detrended before the frequency analysis.

**Use it** when you have a light curve with per-cadence uncertainties and a set of nuisance vectors
on the same cadences (cotrending basis vectors, an ensemble basis from quiet stars, ramps after
gaps), and you want a spectrum in which those systematics have been accounted for rather than
removed.

**Do not use it** if you need a detrended light curve, if the noise is strongly correlated and you
need a noise model for it (only white noise, `sigma` per cadence, is modelled), or for multi-sector
stitching. It computes spectra, not mode fits.

## Install

The repository is private for now. With access to it:

```bash
git clone https://github.com/benjaminpope/sippy.git
cd sippy
pip install -e .
```

It needs Python 3.12 or later, `jax`, `numpy`, `scipy` and `astropy`. Importing `sippy` switches
JAX to 64-bit floats (`jax_enable_x64`) for the whole session.

## Example

A sinusoid at 12 cycles per day in two runs of data with a gap between them, with the ramp basis
for the gap fitted jointly:

```python
import numpy as np
import sippy

t = np.r_[np.arange(1500), 2000 + np.arange(1500)] / 720.0   # days: two runs, one gap
sigma = np.full(t.size, 100.0)
y = 300.0 * np.cos(2 * np.pi * 12.0 * t) + np.random.default_rng(0).normal(0.0, sigma)

rb = sippy.ramp_basis(t, sigma, taus=sippy.DWARF_TAUS, fit_mean=True)
A, lam = sippy.combine_bases(None, None, rb)   # pass (cbv_vectors, None, rb) to add co-trending vectors
freqs = np.linspace(0.5, 100.0, 2000)          # cycles per day, because t is in days
pg = sippy.periodogram(t, y, sigma, freqs, basis=A, Lambda=lam, fit_mean=True)

i = np.argmax(pg.amplitude)
print(f"peak at {pg.freq[i]:.2f} c/d, amplitude {pg.amplitude[i]:.0f}, leverage {pg.leverage[i]:.3f}")
```

A fuller worked example, with a synthetic TESS-like light curve, slow trends, a ramp and a comb of
oscillation modes, compared with a plain Lomb-Scargle spectrum, is in
[docs/example.md](example.md) (the executed notebook is
[docs/notebooks/example.ipynb](https://github.com/benjaminpope/sippy/blob/main/docs/notebooks/example.ipynb)). A second example runs sippy on public TESS
data of the solar-like oscillator ν Indi and compares it with published mode frequencies and with
SPOC's own co-trending: [docs/nu_indi.md](nu_indi.md).

## Main functions

| Function | What it does |
|---|---|
| `periodogram(t, y, sigma, freqs, basis, Lambda, fit_mean)` | The spectrum: amplitude, `z`, fitted coefficients, their covariance and leverage at each frequency (a `Periodogram`). |
| `calibrate_null(t, sigma, freqs, basis, Lambda, ...)` | Passes simulated noise (white by default, or your own sampler) through the same fit: false-alarm levels for `z` (`fap_level`), the noise floor (`noise_amp2`) and a power-density scale (`psd_scale`). |
| `systematics_curve(t, y, sigma, basis, Lambda)` | The fitted systematics at zero signal, for plotting only. |
| `lambda_from_coefficients(coeffs)` | Diagonal prior variances for the basis from the coefficients of an ensemble of stars (robust scatter). |
| `build_basis(flux, mask, k)` | A basis of `k` common-mode vectors from an `(n_star, n_cad)` matrix of light curves (robust PCA that allows missing cadences). |
| `choose_k(flux, mask, k_max)` | Chooses `k` by cross-validation over held-out stars. |
| `fit_coefficients(vectors, y, mask)` | Least-squares coefficients of one light curve on the basis vectors. |
| `screen_variables(t_days, flux, ...)` | Flags variable or noisy stars in the ensemble before the basis is built. |
| `load_spoc_cbvs(path, cadenceno=..., time_btjd=...)` | Reads TESS SPOC cotrending basis vectors onto your cadences (`NaN` where they have none). |
| `K2scStar`, `build_basis_from_k2sc(stars, k, input)` | Builds the basis from per-star k2sc outputs (`input="k2sc_corrected"` by default). `run_k2sc` runs k2sc on one star; k2sc is optional and not installed with sippy. |
| `ramp_basis(t, sigma, ...)`, `combine_bases(basis, Lambda, ramp)`, `split_segments(t, gap)` | Ramps and step offsets after data gaps, and stacking them onto another basis. |
| `spline_basis(t, sigma, knot_hours=6.0)` | Cubic B-splines for slow trends, one spline per segment between gaps, with flat priors (see [Splines for slow trends](#splines-for-slow-trends)). `t` in days. |
| `smooth_basis(t, vectors, window_hours=3.0, gap=0.15)` | Opt-in Savitzky-Golay low-pass filter of basis vectors (e.g. CBVs) within each gap-free segment, so their cadence-to-cadence noise is not injected into the fit. `t` in days. |

The [API reference](api.md) has the full signatures and docstrings, and
[Method](method.md) has the equations and the tests on real data.

## Units and conventions

* **Frequencies are in the inverse of your time unit.** `periodogram` and `calibrate_null` use
  `freqs` in whatever units `1/t` has. The ramp functions take `t` in **days**, so with a ramp
  basis `freqs` must be in **cycles per day** (1 c/d = 11.574 µHz). `screen_variables` takes
  `t_days` in days and its frequency bands in µHz.
* **`Lambda` is a prior variance**, not a regularisation strength: one entry per basis column,
  the prior variance of that column's coefficient. `inf` means a flat prior (that column is fitted
  freely); `Lambda=None` means flat priors on every column. A `(K, K)` covariance is accepted by
  `periodogram`, but not by `combine_bases`.
* **`fit_mean` must be the same in `ramp_basis` and `periodogram`.** With `fit_mean=True`
  (the default in both) `periodogram` fits a constant with a flat prior and `ramp_basis` leaves out
  the first segment's offset column and centres its columns; with `fit_mean=False` the offsets of
  every segment carry the mean.
* **Amplitude and `z` are different things.** `amplitude` is the fitted sinusoid amplitude in the
  units of `y`. `z` is the improvement in chi-squared from adding the sinusoid, which uses `sigma`:
  with no signal and correct `sigma` it follows a chi-squared distribution with 2 degrees of freedom
  at each frequency. Use `calibrate_null` for false-alarm levels rather than that formula, since
  `sigma` is rarely exactly right and the frequencies of a grid are not independent.
* **`leverage`** is the fraction of the information about a sinusoid at that frequency that
  survives fitting the basis: near 1 the spectrum is as sensitive as without the basis; near 0 the
  basis can absorb a sinusoid there, so neither a peak nor its absence means much.
* Cadences with non-finite `t`, `y`, `sigma` or basis values raise an error: drop them first
  (`sippy.spoc.valid_cadences` gives the mask). A test frequency whose sinusoid lies in the span of
  flat-prior basis columns (`Lambda` `inf` or `None`) makes the fit singular: the leverage is 0 up
  to rounding (it can come out as a tiny negative number), `cov` is huge or infinite, and
  `amplitude` is meaningless, with no error raised. With finite prior variances the leverage stays
  above 0.

## Ramps after data gaps

After a downlink or safe-mode gap, space-telescope light curves often jump and relax roughly
exponentially over about a day. `ramp_basis(t, sigma, ...)` builds a deterministic basis of
segment-anchored decaying exponentials and per-segment step offsets from timestamps `t` (in days)
and per-cadence or scalar `sigma`. A new segment starts after any gap longer than `gap` (default
0.15 d); each segment of at least `min_points` cadences gets one exponential for each time constant
in `taus` no longer than `max_tau_fraction` of the segment's length. The columns come with ridge
prior variances `Lambda` scaled to `1 / (l2 * sum(1 / sigma**2))` (`l2_exp` for the exponentials,
`l2_offset` for the offsets). Because `t` is in days throughout `sippy.ramps`, `freqs` passed to
`sippy.periodogram` must be in **cycles per day** (or converted consistently by the caller). The
ramp basis is always marginalised jointly inside `sippy.periodogram` (alone or stacked onto an
ensemble/CBV basis via `combine_bases`), never subtracted from the light curve beforehand.

This functionality is exploratory: the preset time constants (`DWARF_TAUS` = 0.1, 0.3, 0.8 and
2 d; `GIANT_TAUS` = 0.08 and 0.25 d), gap threshold, and ridge strengths (`l2_exp`, `l2_offset`)
are defaults chosen on a handful of stars and are not tuned for the user's data.

## Splines for slow trends

To remove slow trends inside the fit, combine `spline_basis` with the **raw** co-trending vectors:

```python
spline = sippy.spline_basis(t, sigma, knot_hours=6.0)     # t in days
A, lam = sippy.combine_bases(cbv_vectors, None, spline)   # raw vectors, shape (N, K)
pg = sippy.periodogram(t, y, sigma, f_uhz / 11.574, basis=A, Lambda=lam)
```

Use no high-pass filter first and no ramp basis. The knots are at most 6 hours apart, in each
segment between gaps, and the splines have flat priors. A segment too short for its knots raises an
error: drop those cadences.

**Warning:** with the default `knot_hours=6.0`, do not use this for stars that oscillate below about
60 µHz, because the splines remove that signal. Sensitivity below about 25 µHz is lost. Shorter
knot spacings move both limits up in frequency, in proportion to `1 / knot_hours`, and so do short
segments, whose knots are closer than `knot_hours`.

## Smoothing basis vectors

Co-trending vectors carry cadence-to-cadence noise of their own, and when their fitted
coefficients are large (very bright stars with large slow systematics) that noise enters the fit at
every frequency. `smooth_basis(t, vectors)` is an opt-in helper that nothing calls by default: it
applies a Savitzky-Golay low-pass filter (`polyorder=2`, `mode="interp"`, a 3-hour window by
default) to each column within each gap-free segment found by `split_segments`, with `t` in days;
segments too short for the window are left unchanged. By default (`standardise=False`) the vectors
keep their scale, so a `Lambda` fitted for the unsmoothed basis still applies; with
`standardise=True` each column is rescaled to zero mean and unit standard deviation, and `Lambda`
must be refitted on the smoothed vectors.

```python
smooth = sippy.smooth_basis(t, cbv_vectors)     # t in days, cbv_vectors of shape (N, K)
pg = sippy.periodogram(t, y, sigma, freqs, basis=smooth)
```

Smoothed vectors keep only variations slower than about 3 hours (half-power near 97 µHz for the
default window), so they stop injecting their own fast noise, but they also stop removing real fast
common-mode signal such as pointing jitter. In a test with the eight SPOC co-trending vectors on
three stars (Pollux sector 20, Procyon sector 7, alpha Cen sector 99; 56 light curves), the joint fit
recovered injected amplitudes and kept the leverage at 0.995 or above in every science band above
about 20 µHz with raw or smoothed vectors; below about 20 µHz smoothing lowered the leverage
(median 0.48 against 0.68 at 2 µHz). The noise in the science band moved either way: median power
with smoothed vectors over raw was 1.06 for Pollux (60–120 µHz), 1.27 for Procyon (700–1400 µHz),
and 0.85 and 0.88 for alpha Cen A and B (2000–2800 µHz and near 4100 µHz), although smoothing did
remove all 25 cases where raw vectors had raised the white-noise level above 1.5 times that of the
unregressed light curve. That is one basis on three stars, and smoothing is not a recommended
default: compare raw and smoothed vectors on your own star, in the band you care about.

## Status and caveats

This is a first version (0.0.1) and it is exploratory: names and defaults may change.

* The defaults were chosen on a handful of stars: the ramp settings above, and the k2sc
  position-corrected flux as the default basis input, on one TESS field (see
  [Method](method.md)). Neither is tuned for your data.
* The noise model is white (`sigma` per cadence); there is no Gaussian-process noise model.
* No multi-sector stitching.
* The k2sc call itself (`run_k2sc`) is untested: k2sc needs about 17 GB and a minute per star, so
  the tests use synthetic k2sc components.
* `psd_scale` from `calibrate_null` is a convention (`N dt / 2`), not Parseval's theorem: the fit
  does not preserve power, so use `noise_amp2` for the actual noise floor.

## Documentation

The documentation in [`docs/`](index.md) is built with
[zensical](https://zensical.org) using `mkdocs.yml`:

```bash
pip install -e '.[docs]'
zensical serve
```

The site is not published yet. `docs/index.md`, `docs/example.md` and `docs/nu_indi.md` are generated: edit
`README.md` or the notebook, then run `python docs/scripts/sync_docs.py`.

## Development

`uv venv --python 3.12 .venv && uv pip install -e '.[test]'`, then `pytest -q` (about 10 s, all
synthetic). CI runs the same on Python 3.12 with CPU-only JAX and no k2sc.
