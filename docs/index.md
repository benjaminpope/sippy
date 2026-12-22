<!-- AUTO-GENERATED FROM README.md by docs/scripts/sync_docs.py. Edit README.md, not this file. -->
# sippy

sippy computes the power spectrum of a light curve while fitting its systematics (such as trends
shared with other stars on the CCD) at the same time. Nothing is subtracted first, so cleaning
cannot quietly remove real oscillations. The result is a spectrum, not a corrected light curve.
It was written for halo photometry of very bright TESS stars.

## When to use it

**Use it** when you have a light curve with error bars, and time series that describe its
systematics, such as the TESS co-trending vectors.

**Do not use it** if you need a cleaned light curve, if your noise is strongly correlated (only
white noise is modelled), or to join several sectors. It does not fit oscillation modes.

## Install

The repository is private, so first ask Ben Pope for access and sign in to GitHub: run
`gh auth login` ([GitHub CLI](https://cli.github.com)) and choose HTTPS, or use an SSH key and put
`git+ssh://git@github.com/benjaminpope/sippy.git` in place of the `git+https` address below. Then:

```bash
pip install "sippy-astro @ git+https://github.com/benjaminpope/sippy.git"
```

The package is called `sippy-astro`, but in Python you still write `import sippy`.
Do **not** run `pip install sippy`: it installs an unrelated package.

To change the code, clone the repository and install your copy in editable mode instead:

```bash
git clone https://github.com/benjaminpope/sippy.git
cd sippy
pip install -e .
```

It needs Python 3.12 or later, and switches JAX to 64-bit floats when imported.

## From a light curve to a power spectrum

This example uses one TESS sector of ν Indi. Run `pip install lightkurve matplotlib`. Then get the
co-trending vector (CBV) file: in the
[sector 1 download script](https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_1_cbv.sh),
run the line containing `s0001-3-2` (camera 3, CCD 2) in your working folder.

```python
import lightkurve as lk
import matplotlib.pyplot as plt
import numpy as np
import sippy
from sippy.spoc import valid_cadences

# SAP flux, not PDCSAP: sippy fits the systematics itself.
search = lk.search_lightcurve("TIC 317019578", author="SPOC", exptime=120, sector=1)   # nu Indi
lc = search.download(flux_column="sap_flux")
t = lc.time.value                                      # days
flux = np.asarray(lc.flux.value, dtype=float)

# Drop points that are not finite, and convert to parts per million (ppm).
ok = valid_cadences(t, flux)
t, flux = t[ok], flux[ok]
y = (flux / np.median(flux) - 1) * 1e6

# The noise on each point, from the scatter between neighbouring points
# (the pipeline's error bars can be too small for bright stars).
sigma = np.full(t.size, 1.4826 * np.median(np.abs(np.diff(y))) / np.sqrt(2))

# Load the co-trending vectors, and drop points that they do not cover.
cbv = sippy.load_spoc_cbvs("tess2018206045859-s0001-3-2-0120-s_cbv.fits", time_btjd=t)
ok = valid_cadences(cbv)
t, y, sigma, cbv = t[ok], y[ok], sigma[ok], cbv[ok]

# Add splines with knots every 6 hours, to follow slow trends.
spline = sippy.spline_basis(t, sigma, knot_hours=6.0)
A, lam = sippy.combine_bases(cbv, None, spline)

f_uhz = np.arange(60.0, 2000.0, 0.1)                   # frequencies in µHz
# t is in days, so sippy wants cycles per day: 1 cycle per day is 11.574 µHz.
pg = sippy.periodogram(t, y, sigma, f_uhz / 11.574, basis=A, Lambda=lam)

plt.plot(f_uhz, pg.amplitude**2, lw=0.5)
plt.xlabel("frequency [µHz]")
plt.ylabel("power [ppm$^2$]")
plt.show()
```

**Warning:** these 6-hour splines remove signal below about 60 µHz, and sensitivity below about
25 µHz is lost. For slower stars, see [Choosing a basis](choosing-a-basis.md). Do not
high-pass filter the light curve first.

For your own star, change the name, sector and CBV file; `print(lc.sector, lc.camera, lc.ccd)`
shows which you need. If `spline_basis` says a stretch of data is too short, drop those points.

## How to read the result

* `pg.amplitude` is the height of the fitted sinusoid at each frequency, here in ppm.
* `pg.z` says how much the sinusoid improves the fit, and is only as reliable as `sigma`.
* `pg.leverage` (0 to 1) is the sensitivity left after the systematics fit: near 0, neither a peak
  nor its absence says much.
* `sippy.calibrate_null(t, sigma, f_uhz / 11.574, basis=A, Lambda=lam)` simulates white noise, and
  its `.fap_level(0.01, max_over_freq=True)` is the `z` that such noise exceeds anywhere in your
  frequency range only 1% of the time (granulation and other slow noise are not included).

## More

* [Choosing a basis](choosing-a-basis.md)
* Worked examples: [synthetic](example.md) and [ν Indi](nu_indi.md)
* [API reference](api.md): functions, units and caveats
* [Method](method.md): equations and tests on real data
* [Development](development.md): tests and building these pages

This is a first version (0.0.1): names and defaults may change.
