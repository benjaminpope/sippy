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
on the same cadences (cotrending basis vectors, an ensemble basis from quiet stars, splines for
slow trends, ramps after gaps), and you want a spectrum in which those systematics have been
accounted for rather than removed.

**Do not use it** if you need a detrended light curve, if the noise is strongly correlated and you
need a noise model for it (only white noise, `sigma` per cadence, is modelled; there is no
Gaussian-process noise model), or for multi-sector stitching. It computes spectra, not mode fits.

## Which basis should I use?

For a star that oscillates above about 60 µHz, start with 6-hour splines (`spline_basis`) plus the
raw co-trending vectors, with flat priors. Use no high-pass filter first and no ramp basis.

**Warning:** these 6-hour splines remove signal below about 60 µHz, and sensitivity below about
25 µHz is lost. Do not use them for stars that oscillate more slowly.

[Choosing a basis](choosing-a-basis.md) says what to do for those stars, and when to use ramps
or smoothed vectors.

## Install

The repository is private, so first ask Ben Pope for access and sign in to GitHub: run
`gh auth login` ([GitHub CLI](https://cli.github.com)) and choose HTTPS, or use an SSH key and put
`git+ssh://git@github.com/benjaminpope/sippy.git` in place of the `git+https` address below. Then:

```bash
pip install "sippy-astro @ git+https://github.com/benjaminpope/sippy.git"
```

The package is called `sippy-astro`, but in Python you still write `import sippy`.

Do **not** run `pip install sippy`: it installs an unrelated package.

If you want to change the code, clone the repository and install your copy in editable mode instead:

```bash
git clone https://github.com/benjaminpope/sippy.git
cd sippy
pip install -e .
```

It needs Python 3.12 or later, `jax`, `numpy`, `scipy` and `astropy`. Importing `sippy` switches
JAX to 64-bit floats (`jax_enable_x64`) for the whole session.

## Example

A sinusoid at 12 cycles per day (139 µHz) in two runs of data with a gap between them. On top of it
are a slow trend, and a sawtooth that jumps back every 0.9 days. A made-up co-trending vector
describes the sawtooth, and the splines take the slow trend:

```python
import numpy as np
import sippy

t = np.r_[np.arange(1500), 2000 + np.arange(1500)] / 720.0   # days: two runs, one gap
sigma = np.full(t.size, 100.0)
noise = np.random.default_rng(0).normal(0.0, sigma)

cbv_vectors = ((t / 0.9) % 1.0)[:, None]        # stand-in co-trending vector, shape (N, K)
trend = 1000.0 * np.sin(2 * np.pi * t / 3.0) + 500.0 * cbv_vectors[:, 0]
y = 300.0 * np.cos(2 * np.pi * 12.0 * t) + trend + noise

spline = sippy.spline_basis(t, sigma, knot_hours=6.0)
A, lam = sippy.combine_bases(cbv_vectors, None, spline)
freqs = np.linspace(5.2, 100.0, 2000)           # cycles per day; 5.2 c/d is 60 µHz
pg = sippy.periodogram(t, y, sigma, freqs, basis=A, Lambda=lam)

i = np.argmax(pg.amplitude)
print(f"peak at {pg.freq[i]:.2f} c/d, amplitude {pg.amplitude[i]:.0f}, leverage {pg.leverage[i]:.3f}")
```

A fuller worked example, with a synthetic TESS-like light curve, slow trends, a ramp and a comb of
oscillation modes, compared with a plain Lomb-Scargle spectrum, is in
[docs/example.md](example.md) (the executed notebook is
[docs/notebooks/example.ipynb](https://github.com/benjaminpope/sippy/blob/main/docs/notebooks/example.ipynb)). It uses ramps, not splines, because
its star is a red giant at 60 µHz. A second example runs sippy on public TESS data of the
solar-like oscillator ν Indi, again with ramps, and compares it with published mode frequencies and
with SPOC's own co-trending: [docs/nu_indi.md](nu_indi.md).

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
| `spline_basis(t, sigma, knot_hours=6.0)` | Cubic B-splines for slow trends, one spline per segment between gaps, with flat priors. The default knots remove signal below about 60 µHz (see [Splines for slow trends](choosing-a-basis.md#splines-for-slow-trends)). |
| `ramp_basis(t, sigma, ...)`, `split_segments(t, gap)` | Ramps and step offsets after data gaps, and the segments between gaps (see [Ramps after data gaps](choosing-a-basis.md#ramps-after-data-gaps)). |
| `combine_bases(basis, Lambda, ramp)` | Stacks a spline or ramp basis onto another basis. |
| `smooth_basis(t, vectors, window_hours=3.0, gap=0.15)` | Opt-in low-pass filter of basis vectors within each gap-free segment (see [Smoothing basis vectors](choosing-a-basis.md#smoothing-basis-vectors)). |

The [API reference](api.md) has the full signatures and docstrings, and
[Method](method.md) has the equations and the tests on real data.

## Units and conventions

* **Frequencies are in the inverse of your time unit.** `periodogram` and `calibrate_null` use
  `freqs` in whatever units `1/t` has. `ramp_basis`, `spline_basis`, `smooth_basis` and
  `split_segments` take `t` in **days**, so with these `freqs` must be in **cycles per day**
  (1 c/d = 11.574 µHz). `screen_variables` takes `t_days` in days and its frequency bands in µHz.
* **`Lambda` is a prior variance**, not a regularisation strength: one entry per basis column,
  the prior variance of that column's coefficient. `inf` means a flat prior (that column is fitted
  freely); `Lambda=None` means flat priors on every column. A `(K, K)` covariance is accepted by
  `periodogram`, but not by `combine_bases`.
* **`fit_mean` must be the same in `ramp_basis` or `spline_basis` and in `periodogram`.** With
  `fit_mean=True` (the default in all three) `periodogram` fits a constant with a flat prior, and
  the basis leaves out one column (the first segment's offset or first spline) and centres its
  columns; with `fit_mean=False` the columns of every segment carry the mean.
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

## Status and caveats

This is a first version (0.0.1) and it is exploratory: names and defaults may change.

* The defaults were chosen on a handful of stars: the
  [ramp settings](choosing-a-basis.md#ramps-after-data-gaps), and the k2sc position-corrected
  flux as the default basis input, on one TESS field (see [Method](method.md)). Neither is
  tuned for your data.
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
