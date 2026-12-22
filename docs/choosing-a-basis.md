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

The code on this page carries on from
[From a light curve to a power spectrum](index.md#from-a-light-curve-to-a-power-spectrum), which sets
`t`, `y`, `sigma`, `f_uhz` and the co-trending vectors `cbv`. Run that first.

To remove slow trends inside the fit, combine `spline_basis` with the **raw** co-trending vectors:

```python
spline = sippy.spline_basis(t, sigma, knot_hours=6.0)     # t in days
A, lam = sippy.combine_bases(cbv, None, spline)           # raw vectors, shape (N, K)
pg = sippy.periodogram(t, y, sigma, f_uhz / 11.574, basis=A, Lambda=lam)   # f_uhz in µHz
```

`cbv` has one row per cadence. With your own data, first drop cadences where it is `NaN`
(`sippy.spoc.valid_cadences` gives the mask).

Use no high-pass filter first and no ramp basis. The knots (where the pieces of a spline join) are
at most 6 hours apart, in each segment between gaps, and the splines have flat priors. A segment
too short for its knots raises an error: drop those cadences.

**Warning:** with the default `knot_hours=6.0`, do not use this for stars that oscillate below about
60 µHz, because the splines remove that signal. Sensitivity below about 25 µHz is lost. Shorter
knot spacings move both limits up in frequency, in proportion to `1 / knot_hours`, and so do short
segments, whose knots are closer than `knot_hours`.

## Ramps after data gaps

After a gap in the data (a downlink or a safe mode), the flux from a space telescope often jumps and
then settles over about a day. `ramp_basis` follows this with a step and a few decaying
exponentials in each stretch of data between gaps:

```python
ramp = sippy.ramp_basis(t, sigma)        # t in days; for a giant add taus=sippy.GIANT_TAUS
A, lam = sippy.combine_bases(cbv, None, ramp)
pg = sippy.periodogram(t, y, sigma, f_uhz / 11.574, basis=A, Lambda=lam)   # f_uhz in µHz
```

The ramps are fitted together with each sinusoid, not subtracted first. The default settings were
chosen on a handful of stars and are not tuned for your data; the
[API reference](api.md#ramps-and-splines) lists them.

## Smoothing basis vectors

Co-trending vectors carry fast noise of their own. On very bright stars with large slow systematics
that noise can get into the fit at every frequency. `smooth_basis` smooths the vectors first;
nothing does this unless you ask.

```python
smooth = sippy.smooth_basis(t, cbv)             # t in days
pg = sippy.periodogram(t, y, sigma, f_uhz / 11.574, basis=smooth)
```

Smoothed vectors keep only variations slower than about 3 hours (below about 97 µHz). So they add
less of their own noise, but they also stop removing real fast signal that the stars share, such as
pointing jitter. They also lower the sensitivity at the lowest frequencies. The noise in your band
can go down or up, so smoothing is not a recommended default: compare raw and smoothed vectors on
your own star, in the band you care about. The settings are in the
[API reference](api.md#smoothing-basis-vectors).
