<!-- AUTO-GENERATED FROM docs/notebooks/nu_indi.ipynb by docs/scripts/sync_docs.py. -->
# Tutorial: oscillations of ν Indi

We compute the power spectrum of ν Indi, a bright subgiant with solar-like oscillations, from its public TESS Sector 1 light curve. sippy fits the systematics (trends that come from the spacecraft and not from the star) together with each test sinusoid, so we never have to clean the light curve first. The modes of this star were already found in this sector by [Chaplin et al. (2020)](https://doi.org/10.1038/s41550-019-0975-9), so you can check the result against theirs.

You need `pip install lightkurve matplotlib` as well as sippy. You also need one file of *co-trending vectors*: time series of the trends that many stars on the same detector share. Open the [Sector 1 download script](https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_1_cbv.sh) from MAST and run the line that contains `s0001-3-2` (camera 3, CCD 2) in the folder of this notebook.

## 1. The light curve

We take the SAP flux (the pipeline's simple sum of pixels), not PDCSAP, because sippy should see the systematics and fit them itself. We convert it to parts per million (ppm). For the noise on each point we use the scatter between neighbouring points, because the pipeline's error bars can be too small for bright stars. If `lightkurve` warns that a `tpfmodel` submodule is not available, you can ignore it: we do not use that part.

```python
import lightkurve as lk
import matplotlib.pyplot as plt
import numpy as np
import sippy

search = lk.search_lightcurve("TIC 317019578", author="SPOC", exptime=120, sector=1)  # nu Indi
lc = search.download(flux_column="sap_flux").remove_nans()
t = lc.time.value                                                    # days
y = (np.asarray(lc.flux.value, dtype=float) / np.median(lc.flux.value) - 1) * 1e6    # ppm
sigma = 1.4826 * np.median(np.abs(np.diff(y))) / np.sqrt(2)          # noise per point, ppm
print(f"{t.size} points over {t[-1] - t[0]:.1f} days; noise {sigma:.0f} ppm per point")
```

```text
lightkurve/prf/__init__.py:7: UserWarning: Warning: the tpfmodel submodule is not available without oktopus installed, which requires a current version of autograd. See #1452 for details.
  warnings.warn(
```

```text
18266 points over 27.9 days; noise 124 ppm per point
```

## 2. What the systematics look like

We give sippy a *basis*: a set of time series that it is allowed to use to explain the systematics. Here it is the eight co-trending vectors, plus *splines* (smooth curves made of short pieces) with a knot, where two pieces join, at least every 6 hours. The splines follow any other slow drift.

```python
# match by cadence number, not time: the two files use different clocks
cbv = sippy.load_spoc_cbvs("tess2018206045859-s0001-3-2-0120-s_cbv.fits", cadenceno=lc.cadenceno)
ok = sippy.spoc.valid_cadences(cbv)                       # drop any point without vectors
t, y, cbv = t[ok], y[ok], cbv[ok]
spline = sippy.spline_basis(t, sigma, knot_hours=6.0)
A, lam = sippy.combine_bases(cbv, None, spline)
print(f"{t.size} points; {cbv.shape[1]} co-trending vectors and {spline.vectors.shape[1]} spline columns")
```

```text
18266 points; 8 co-trending vectors and 113 spline columns
```

## 3. The spectrum

Now we compute the spectrum. Our times are in days, so sippy wants frequencies in cycles per day, and 1 cycle per day is 11.574 µHz. The power plotted is the squared amplitude of the fitted sinusoid. This cell takes the longest, up to a minute or so.

```python
f = np.arange(60.0, 1000.0, 0.1)                                       # µHz
pg = sippy.periodogram(t, y, sigma, f / 11.574, basis=A, Lambda=lam)
plt.figure(figsize=(9, 3))
plt.plot(f, pg.amplitude**2, lw=0.6)
plt.xlabel("frequency [µHz]")
plt.ylabel("power [ppm$^2$]")
plt.title("ν Indi, TESS Sector 1: sippy")
plt.show()
```

![nu_indi output 7.1](generated/nu_indi_cell007_out01.png)

The hump of peaks between about 200 and 450 µHz is the star's oscillations. Below 60 µHz there is nothing to look at, because the 6-hour splines remove signal there.

## 4. The modes, and a plain spectrum

We zoom in and compare with a plain Lomb-Scargle spectrum of the same light curve, which is what sippy computes when you give it no basis. The dotted lines are five published mode frequencies: the modes of angular degree ℓ = 0 (those where the whole star swells and shrinks together) from Table 1 of Chaplin et al. (2020).

```python
zoom = (f > 200) & (f < 450)
plain = sippy.periodogram(t, y, sigma, f[zoom] / 11.574)               # no basis: Lomb-Scargle
power = {"sippy": pg.amplitude[zoom] ** 2, "plain Lomb-Scargle": plain.amplitude**2}

fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True, sharey=True)
for ax, (name, p), colour in zip(axes, power.items(), ["C0", "0.4"]):
    ax.plot(f[zoom], p, lw=0.7, color=colour)
    for nu in [238.52, 262.93, 287.72, 338.38, 363.70]:                # published l = 0 modes, µHz
        ax.axvline(nu, color="C3", ls=":", lw=1, zorder=0)
    ax.set_title(f"{name}: median power {np.median(p):.1f}, highest peak {p.max():.0f} ppm$^2$")
    ax.set(ylim=(0, 450), ylabel="power [ppm$^2$]")          # cuts off the tallest peak
axes[1].set_xlabel("frequency [µHz]")
plt.tight_layout()
plt.show()
```

![nu_indi output 9.1](generated/nu_indi_cell009_out01.png)

The tallest peak, near 338 µHz, goes off the top of both panels, so that the other modes can be seen: it reaches 1211 ppm² with sippy and 1161 ppm² with Lomb-Scargle. The tall peaks are the same in both spectra and sit at the same frequencies, so for this star a plain Lomb-Scargle spectrum of the SAP flux already finds the modes. Some weaker marked modes, such as the one at 262.93 µHz, barely rise above the noise in either. The difference is in the noise: the typical (median) power from 200 to 450 µHz is about a third lower with sippy, 6.7 against 10.3 ppm². The heights of single peaks differ too, some up and some down, so do not read a mode's height from one sector as precise. sippy is not the only way to get there: in the [tests on ν Indi](nu_indi_tests.md), a plain spectrum of the pipeline's corrected flux (PDCSAP) is about as quiet.

## 5. Where can we trust it?

The *leverage* says how much of a sinusoid survives fitting the basis, at each frequency. At 1 nothing is lost. Near 0 the basis can imitate the sinusoid, so neither a peak nor its absence means anything there.

```python
grid = np.geomspace(10.0, 1000.0, 100)                                 # µHz
leverage = sippy.periodogram(t, y, sigma, grid / 11.574, basis=A, Lambda=lam).leverage
plt.figure(figsize=(9, 2.8))
plt.semilogx(grid, leverage)
plt.axvspan(200, 450, color="C1", alpha=0.2, label="oscillations of ν Indi")
plt.xlabel("frequency [µHz]")
plt.ylabel("leverage")
plt.legend()
plt.show()
```

![nu_indi output 11.1](generated/nu_indi_cell011_out01.png)

The leverage is close to 1 across the oscillations, so the basis costs almost nothing there. It falls towards 0 at low frequency, where the splines take over. A star that oscillates below about 60 µHz needs a different basis: see [Choosing a basis](choosing-a-basis.md).

**For your own star**, change the name, the sector and the vector file (`print(lc.sector, lc.camera, lc.ccd)` shows which file you need). The [tests on ν Indi](nu_indi_tests.md) page goes further, with false-alarm levels and an échelle diagram.
