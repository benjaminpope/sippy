# Choosing a basis

The *basis* is the set of time series that sippy may use to explain the systematics. It fits them
together with each test sinusoid. Each column of the basis is one time series, on the same times as
your light curve, such as a trend shared with other stars on the CCD. This page says which columns
to use.

## Which basis should I use?

**If your star oscillates above about 60 µHz**, start with this. The
[ν Indi tutorial](nu_indi.md) does exactly this:

* the co-trending vectors for your star's camera and CCD, unsmoothed, for example from
  `load_spoc_cbvs`;
* [splines](#splines-for-slow-trends) with a knot every 6 hours, for slow trends
  (`spline_basis`);
* flat priors on both, which means that the fit may give each column any size;
* no high-pass filter (removing slow variations before the spectrum) and no ramps.

**If your star oscillates below about 60 µHz:**

* Leave out the 6-hour splines, because they remove that signal. Shorter knot spacings make this
  worse.
* Fit the co-trending vectors, and add [ramps](#ramps-after-data-gaps) if the light curve jumps
  after data gaps. For a red giant, use the shorter ramp times, `taus=sippy.GIANT_TAUS`. The default,
  `DWARF_TAUS`, adds longer ramps, which cost more sensitivity at the lowest frequencies.
* Be careful with [smoothed vectors](#smoothing-basis-vectors): smoothing lowers the sensitivity at
  the lowest frequencies.

**Other cases:**

* The co-trending vectors are adding their own fast noise, as can happen for very bright stars: try
  [smoothing them](#smoothing-basis-vectors), and compare with the unsmoothed ones.
* You have no co-trending vectors, or want your own: build them from quiet stars with
  `build_basis` (see [Method](method.md#building-a-basis)).

Whatever you choose, check the `leverage`. Where it is near 0 the basis can imitate a sinusoid, so
neither a peak nor its absence means much.

The code below carries on from
[From a light curve to a power spectrum](index.md#from-a-light-curve-to-a-power-spectrum), which sets
`t`, `y`, `sigma`, `cbv` and the frequencies `f` (in µHz). Run that first.

## Splines for slow trends

A spline is a smooth curve made of short pieces; a *knot* is where two pieces join.

```python
spline = sippy.spline_basis(t, sigma, knot_hours=6.0)     # t in days
A, lam = sippy.combine_bases(cbv, None, spline)           # A: basis, lam: its priors
pg = sippy.periodogram(t, y, sigma, f / 11.574, basis=A, Lambda=lam)
```

`cbv` has one row per point of the light curve. With your own data, first drop the points where it
is not finite (`sippy.spoc.valid_cadences` says which to keep).

The knots are at most 6 hours apart, within each stretch of data between gaps. A stretch too short
for its knots raises an error: drop those points.

**Warning:** with the default `knot_hours=6.0`, do not use splines for stars that oscillate below
about 60 µHz, because they remove that signal. Sensitivity below about 25 µHz is lost. Shorter knot
spacings move both limits up in frequency, in proportion to `1 / knot_hours`, and so do short
stretches of data, whose knots are closer than `knot_hours`.

## Ramps after data gaps

After a gap in the data (when the spacecraft sends data home, or recovers from a fault), the flux
often jumps and then settles over about a day. `ramp_basis` follows this with a step and a few
decaying exponentials in each stretch of data between gaps:

```python
ramp = sippy.ramp_basis(t, sigma)        # t in days; for a giant add taus=sippy.GIANT_TAUS
A, lam = sippy.combine_bases(cbv, None, ramp)
pg = sippy.periodogram(t, y, sigma, f / 11.574, basis=A, Lambda=lam)
```

Like the splines, the ramps are fitted together with each sinusoid, not subtracted first. The
default settings were chosen on a handful of stars and are not tuned for your data; the
[API reference](api.md#ramps-and-splines) lists them.

## Smoothing basis vectors

Co-trending vectors carry fast noise of their own. On very bright stars with large slow systematics
that noise can get into the fit at every frequency. `smooth_basis` smooths the vectors first;
nothing does this unless you ask.

```python
smooth = sippy.smooth_basis(t, cbv)             # t in days
A, lam = sippy.combine_bases(smooth, None, sippy.spline_basis(t, sigma))
pg = sippy.periodogram(t, y, sigma, f / 11.574, basis=A, Lambda=lam)
```

Smoothed vectors keep only variations slower than about 3 hours (below about 97 µHz). So they add
less of their own noise, but they also stop removing real fast signal that the stars share, such as
jitter in where the telescope points. They also lower the sensitivity at the lowest frequencies. The
noise at your frequencies can go down or up, so smoothing is not a recommended default: compare
smoothed and unsmoothed vectors on your own star, at the frequencies you care about. The settings
are in the [API reference](api.md#smoothing-basis-vectors).
