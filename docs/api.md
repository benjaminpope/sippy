# API reference

This page lists the main entry points of each module, not every helper. Everything below is
importable from the top level (`import sippy; sippy.periodogram(...)`) except
`sippy.spoc.valid_cadences`, `sippy.basis.ScreenResult` and `sippy.basis.ChooseKResult`, which
are imported from their modules. Importing `sippy` turns on 64-bit floats in JAX.

The equations are on the [Method](method.md) page.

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
| `load_spoc_cbvs(path, cadenceno=..., time_btjd=...)` | Reads TESS SPOC cotrending basis vectors onto your cadences (`NaN` where they have none). Match by `cadenceno`: the file's `TIME` is on a different clock from the light curve's. |
| `K2scStar`, `build_basis_from_k2sc(stars, k, input)` | Builds the basis from per-star k2sc outputs (`input="k2sc_corrected"` by default). `run_k2sc` runs k2sc on one star; k2sc is optional and not installed with sippy. |
| `spline_basis(t, sigma, knot_hours=6.0)` | Cubic B-splines for slow trends, one spline per segment between gaps, with flat priors. The default knots remove signal below about 60 µHz (see [Splines for slow trends](choosing-a-basis.md#splines-for-slow-trends)). |
| `ramp_basis(t, sigma, ...)`, `split_segments(t, gap)` | Ramps and step offsets after data gaps, and the segments between gaps (see [Ramps after data gaps](choosing-a-basis.md#ramps-after-data-gaps)). |
| `combine_bases(basis, Lambda, ramp)` | Stacks a spline or ramp basis onto another basis. |
| `smooth_basis(t, vectors, window_hours=3.0, gap=0.15)` | Opt-in low-pass filter of basis vectors within each gap-free segment (see [Smoothing basis vectors](choosing-a-basis.md#smoothing-basis-vectors)). |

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

This is an early version (0.0.2) and it is exploratory: names and defaults may change.

* The defaults were chosen on a handful of stars: the
  [ramp settings](choosing-a-basis.md#ramps-after-data-gaps), and the k2sc position-corrected
  flux as the default basis input, on one TESS field (see [Method](method.md)). Neither is
  tuned for your data.
* The k2sc call itself (`run_k2sc`) is untested: k2sc needs about 17 GB and a minute per star, so
  the tests use synthetic k2sc components.
* `psd_scale` from `calibrate_null` is a convention (`N dt / 2`), not Parseval's theorem: the fit
  does not preserve power, so use `noise_amp2` for the actual noise floor.

## Periodogram

::: sippy.periodogram
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members:
        - periodogram
        - Periodogram
        - calibrate_null
        - NullCalibration
        - systematics_curve
        - lambda_from_coefficients

## Ramps and splines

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
are defaults chosen on a handful of stars and are not tuned for your data.

::: sippy.ramps
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members:
        - ramp_basis
        - RampBasis
        - spline_basis
        - SplineBasis
        - combine_bases
        - split_segments
        - DWARF_TAUS
        - GIANT_TAUS

## Building a basis

::: sippy.basis
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members:
        - build_basis
        - Basis
        - fit_coefficients
        - screen_variables
        - ScreenResult
        - choose_k
        - ChooseKResult

## TESS SPOC cotrending basis vectors

::: sippy.spoc
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members:
        - load_spoc_cbvs
        - valid_cadences

## k2sc inputs

::: sippy.k2sc_inputs
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members:
        - build_basis_from_k2sc
        - K2scStar
        - K2scBasis
        - ensemble_matrix
        - run_k2sc

## Smoothing basis vectors

`smooth_basis(t, vectors)` is an opt-in helper that nothing calls by default (see [when to use
it](choosing-a-basis.md#smoothing-basis-vectors)): it applies a Savitzky-Golay low-pass filter
(`polyorder=2`, `mode="interp"`, a 3-hour window by default) to each column within each gap-free
segment found by `split_segments`, with `t` in days. A segment shorter than the window is filtered
with a shorter window that fits it, which lets faster variations through there; only segments of a
few cadences are left unchanged. By default (`standardise=False`) the vectors keep their scale, so a
`Lambda` fitted for the unsmoothed basis still applies; with `standardise=True` each column is
rescaled to zero mean and unit standard deviation, and `Lambda` must be refitted on the smoothed
vectors.

::: sippy.smooth
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members:
        - smooth_basis
