<!-- AUTO-GENERATED FROM README.md by docs/scripts/sync_docs.py. Edit README.md, not this file. -->
# sippy

sippy computes the power spectrum of a light curve while fitting its systematics (trends that come
from the spacecraft and not from the star) at the same time. Nothing is subtracted first, so
cleaning cannot quietly remove real oscillations. The result is a spectrum, not a corrected light
curve.

![Power against frequency for ν Indi from 200 to 450 µHz: sharp oscillation peaks at the published mode frequencies, with lower noise between them for sippy than for a plain Lomb-Scargle spectrum](images/nu_indi_modes.png)

*The oscillations of ν Indi from one TESS sector: sippy (top) and a plain Lomb-Scargle spectrum (bottom), with five published modes marked. The tallest peak, near 338 µHz, goes off the top: it reaches 1211 ppm² (top) and 1161 ppm² (bottom).*

sippy is the last of four steps: [mundey](https://github.com/hvidy/mundey) (calibrate the pixels),
[tessbkgd](https://github.com/hvidy/tessbkgd) (subtract the sky),
[halophot](https://github.com/hvidy/halophot) (light curve), then **sippy** (power spectrum). You do
not need the first three if you already have a light curve, as in the example below.

**Do not use sippy** if you need a cleaned light curve, if your noise is strongly correlated (only
white noise is modelled), or to join several sectors. It does not fit oscillation modes.

## Install

```bash
pip install sippy-astro
```

The package is called `sippy-astro`, but in Python you write `import sippy`.
Do **not** run `pip install sippy`: it installs an unrelated package. It needs Python 3.12 or later.

## From a light curve to a power spectrum

This uses one TESS sector of ν Indi. Also run `pip install lightkurve matplotlib`. Then get the file
of co-trending vectors (time series of the trends that stars on the same detector share): in the
[Sector 1 download script](https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_1_cbv.sh),
run the line containing `s0001-3-2` (camera 3, CCD 2) in your working folder.

```python
import lightkurve as lk, matplotlib.pyplot as plt, numpy as np, sippy

search = lk.search_lightcurve("TIC 317019578", author="SPOC", exptime=120, sector=1)  # nu Indi
lc = search.download(flux_column="sap_flux").remove_nans()           # SAP, not PDCSAP
t = lc.time.value                                                    # days
y = (np.asarray(lc.flux.value, dtype=float) / np.median(lc.flux.value) - 1) * 1e6    # ppm
sigma = 1.4826 * np.median(np.abs(np.diff(y))) / np.sqrt(2)          # noise per point, ppm
# match by cadence number, not time: the two files use different clocks
cbv = sippy.load_spoc_cbvs("tess2018206045859-s0001-3-2-0120-s_cbv.fits", cadenceno=lc.cadenceno)
ok = sippy.spoc.valid_cadences(cbv)                                  # drop any point without vectors
t, y, cbv = t[ok], y[ok], cbv[ok]
A, lam = sippy.combine_bases(cbv, None, sippy.spline_basis(t, sigma, knot_hours=6.0))
f = np.arange(60.0, 1000.0, 0.1)                                     # µHz
pg = sippy.periodogram(t, y, sigma, f / 11.574, basis=A, Lambda=lam)  # wants cycles per day
plt.plot(f, pg.amplitude**2, lw=0.5); plt.xlabel("frequency [µHz]"); plt.ylabel("power [ppm$^2$]"); plt.show()
```

**The [ν Indi tutorial](nu_indi.md)** takes this one step at a time, in five cells.

**Warning:** the 6-hour splines remove signal below about 60 µHz, and sensitivity below about
25 µHz is lost. For slower stars, see [Choosing a basis](choosing-a-basis.md). Do not
high-pass filter the light curve first.

For your own star, change the name, sector and vector file; `print(lc.sector, lc.camera, lc.ccd)`
shows which you need. If `spline_basis` says a stretch of data is too short, drop those points.

For a light curve from halophot, read its file with `lc = lk.read("my_star_halo_lc.fits").remove_nans()`.
Then drop the points that its `sigclip` option marked as outliers:
`lc = lc[np.asarray(lc["inlier_mask"], dtype=bool)]`. They are still in the file, and keeping them
raised the noise power by about a third in two tests.

## How to read the result

* `pg.amplitude` is the height of the fitted sinusoid at each frequency, here in ppm.
* `pg.leverage` (0 to 1) is the sensitivity left after the systematics fit. Check it first: trust a
  peak only where it is near 1. Near 0, neither a peak nor its absence says much.
* `pg.z` says how much the sinusoid improves the fit, and is only as reliable as `sigma`.
* A good result has the same peaks, at the same frequencies, when you change the basis a little.
  A peak that comes and goes with your choices is a warning sign.
* `sippy.calibrate_null(t, sigma, f / 11.574, basis=A, Lambda=lam)` simulates white noise, and its
  `.fap_level(0.01, max_over_freq=True)` is the `z` that such noise exceeds anywhere in your
  frequency range only 1% of the time. This level is for white noise only, so granulation (the
  star's own surface noise) and leftover trends can exceed it, and a broad hump of oscillations can
  be real without any single peak above it.

## More

* Tutorial: [ν Indi](nu_indi.md), then the [synthetic example](example.md)
* [Choosing a basis](choosing-a-basis.md)
* [API reference](api.md): functions, units and caveats
* [Method](method.md): equations and tests on real data, and [tests on ν Indi](nu_indi_tests.md)
* [Development](development.md): tests, installing from a clone and building these pages
* Using an AI assistant? Point it to [AGENTS.md](https://github.com/benjaminpope/sippy/blob/main/AGENTS.md).

This is an early version (0.0.2): names and defaults may change. sippy is free software under the
GNU General Public License version 3 ([LICENSE](https://github.com/benjaminpope/sippy/blob/main/LICENSE)).
