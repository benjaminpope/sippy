# Choosing a basis

The basis is the set of systematics that sippy fits together with each test sinusoid. Each column
of the basis is a time series on the same cadences as your light curve, such as a trend shared with
other stars on the CCD. This page says which columns to use.

## Which basis should I use?

**Start with this** if your star oscillates above about 60 µHz:

* 6-hour splines (`spline_basis`) for slow trends;
* the raw co-trending vectors, for example from `load_spoc_cbvs`;
* flat priors on both;
* no high-pass filter first, and no ramp basis.

The code is under [Splines for slow trends](#splines-for-slow-trends). The two worked examples
([synthetic](example.md) and [ν Indi](nu_indi.md)) use ramps instead of splines.

**If your star oscillates below about 60 µHz:**

* Leave out the 6-hour splines, because they remove that signal. Shorter knot spacings make this
  worse.
* Fit the raw co-trending vectors, and add [ramps](#ramps-after-data-gaps) if the light curve jumps
  after data gaps. The [synthetic worked example](example.md) does this for a red giant at 60 µHz,
  with `GIANT_TAUS`. The other preset, `DWARF_TAUS`, adds longer ramps, which cost more
  sensitivity at the lowest frequencies.
* Be careful with [smoothed vectors](#smoothing-basis-vectors): smoothing lowers the sensitivity at
  the lowest frequencies.

**Other cases:**

* The co-trending vectors are adding their own fast noise, as can happen for very bright stars: try
  [smoothing them](#smoothing-basis-vectors), and compare with the raw vectors.
* You have no co-trending vectors, or want your own: build them from quiet stars with
  `build_basis` (see [Method](method.md#building-a-basis)).

Whatever you choose, check the `leverage`. Where it is near 0 the basis can absorb a sinusoid, so
neither a peak nor its absence means much.

## Splines for slow trends

To remove slow trends inside the fit, combine `spline_basis` with the **raw** co-trending vectors:

```python
spline = sippy.spline_basis(t, sigma, knot_hours=6.0)     # t in days
A, lam = sippy.combine_bases(cbv_vectors, None, spline)   # raw vectors, shape (N, K)
pg = sippy.periodogram(t, y, sigma, f_uhz / 11.574, basis=A, Lambda=lam)   # f_uhz in µHz
```

`cbv_vectors` has one row per cadence. Drop cadences where it is `NaN` first
(`sippy.spoc.valid_cadences` gives the mask).

Use no high-pass filter first and no ramp basis. The knots (where the pieces of a spline join) are
at most 6 hours apart, in each segment between gaps, and the splines have flat priors. A segment
too short for its knots raises an error: drop those cadences.

**Warning:** with the default `knot_hours=6.0`, do not use this for stars that oscillate below about
60 µHz, because the splines remove that signal. Sensitivity below about 25 µHz is lost. Shorter
knot spacings move both limits up in frequency, in proportion to `1 / knot_hours`, and so do short
segments, whose knots are closer than `knot_hours`.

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
are defaults chosen on a handful of stars and are not tuned for your data.

## Smoothing basis vectors

Co-trending vectors carry cadence-to-cadence noise of their own, and when their fitted
coefficients are large (very bright stars with large slow systematics) that noise enters the fit at
every frequency. `smooth_basis(t, vectors)` is an opt-in helper that nothing calls by default: it
applies a Savitzky-Golay low-pass filter (`polyorder=2`, `mode="interp"`, a 3-hour window by
default) to each column within each gap-free segment found by `split_segments`, with `t` in days.
A segment shorter than the window is filtered with a shorter window that fits it, which lets
faster variations through there; only segments of a few cadences are left unchanged. By default (`standardise=False`) the vectors
keep their scale, so a `Lambda` fitted for the unsmoothed basis still applies; with
`standardise=True` each column is rescaled to zero mean and unit standard deviation, and `Lambda`
must be refitted on the smoothed vectors.

```python
smooth = sippy.smooth_basis(t, cbv_vectors)     # t in days, cbv_vectors of shape (N, K)
pg = sippy.periodogram(t, y, sigma, freqs, basis=smooth)
```

Smoothed vectors keep only variations slower than about 3 hours (half-power near 97 µHz for the
default window). So they add less of their own fast noise to the fit, but they also stop removing
real fast signal that the stars share, such as pointing jitter. They also lower the sensitivity at
the lowest frequencies. The noise in your band can go down or up, so smoothing is not a recommended
default: compare raw and smoothed vectors on your own star, in the band you care about.
