<!-- AUTO-GENERATED FROM docs/notebooks/nu_indi_tests.ipynb by docs/scripts/sync_docs.py. -->
# Tests on ν Indi

This page tests the method on ν Indi, and uses ramp terms (steps and exponentials after data gaps) instead of the splines of the [tutorial](nu_indi.md). Start with the tutorial if you want to use sippy.

ν Indi is a bright, metal-poor, evolved star whose oscillations were resolved by TESS in sector 1. Chaplin et al. (2020, *Nature Astronomy* 4, 382; [doi:10.1038/s41550-019-0975-9](https://doi.org/10.1038/s41550-019-0975-9)) list 18 mode frequencies from that sector. This page runs sippy on the public SPOC 2-minute light curve of the same sector, using nothing but the light curve and SPOC's co-trending basis vectors (CBVs), and asks what comes out: the oscillation envelope, the modes, the large frequency separation and a significance threshold.

This page downloads real data from MAST, so it needs the network and `astroquery` (`pip install astroquery`), and the notebook is run by hand and committed with its outputs. On a laptop it takes about a minute and a half, most of it the periodograms and the null calibration; the downloads are cached in `.cache/tess`. By the end you should see where sippy's spectrum agrees with a plain Lomb-Scargle spectrum and with SPOC's own co-trended flux, where it does not, and which choices are per-star.

## Getting the data

We need two files from the same sector, camera and CCD: the SPOC 2-minute light curve of the star (TIC 317019578) and the SPOC CBVs for that camera and CCD. The light curve comes from the MAST archive through `astroquery`. The CBV file is found by reading the sector's public download script and picking the entry that matches the camera and CCD read from the light-curve header. Both are cached in `CACHE`, so a second run does not download anything. Change `TIC` and `SECTOR` to use another star.

```python
import urllib.request
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.timeseries import LombScargle
from astroquery import log as astroquery_log
from astroquery.mast import Observations
import sippy
from sippy.spoc import valid_cadences

TIC, SECTOR = 317019578, 1                            # nu Indi
CACHE = Path(".cache/tess")                           # local cache of downloads
CACHE.mkdir(parents=True, exist_ok=True)
astroquery_log.setLevel("ERROR")                      # silence the archive warnings about filters and cloud access

lc_hits = sorted(CACHE.glob(f"**/*-s{SECTOR:04d}-{TIC:016d}-*_lc.fits"))
if not lc_hits:                                       # only ask MAST if the file is not already cached
    obs = Observations.query_criteria(target_name=str(TIC), obs_collection="TESS", provenance_name="SPOC",
                                      sequence_number=SECTOR, t_exptime=[119, 121])
    lc_products = Observations.filter_products(Observations.get_product_list(obs), productSubGroupDescription="LC")
    lc_hits = [Path(Observations.download_products(lc_products, download_dir=str(CACHE))["Local Path"][0])]
lc_path = lc_hits[0]
camera, ccd = (fits.getheader(lc_path)[key] for key in ("CAMERA", "CCD"))

cbv_hits = sorted(CACHE.glob(f"*-s{SECTOR:04d}-{camera}-{ccd}-*_cbv.fits"))
if not cbv_hits:
    script_url = f"https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_{SECTOR}_cbv.sh"
    words = urllib.request.urlopen(script_url).read().decode().split()
    cbv_url = next(w for w in words if w.startswith("https://") and f"-s{SECTOR:04d}-{camera}-{ccd}-" in w)
    urllib.request.urlretrieve(cbv_url, CACHE / cbv_url.split("/")[-1])
    cbv_hits = [CACHE / cbv_url.split("/")[-1]]
cbv_path = cbv_hits[0]
print(f"light curve          {lc_path.name}\nco-trending vectors  {cbv_path.name}\nsector {SECTOR}, camera {camera}, CCD {ccd}")
```

```text
light curve          tess2018206045859-s0001-0000000317019578-0120-s_lc.fits
co-trending vectors  tess2018206045859-s0001-3-2-0120-s_cbv.fits
sector 1, camera 3, CCD 2
```

## Cleaning

We keep only cadences with `QUALITY == 0` and finite fluxes. We take the simple-aperture flux (SAP) as the data, since sippy is meant to do the co-trending itself, and convert it to relative flux in parts per million. SPOC's co-trended flux (PDCSAP) is kept only to compare with. `split_segments` finds the gaps in the time series, which is also where sippy will put its ramp terms.

```python
with fits.open(lc_path) as hdul:
    d = hdul[1].data
    keep = (d["QUALITY"] == 0) & np.isfinite(d["TIME"]) & np.isfinite(d["SAP_FLUX"]) & np.isfinite(d["PDCSAP_FLUX"])
    t, cadenceno = d["TIME"][keep].astype(float), d["CADENCENO"][keep]
    sap, sap_err, pdc = (d[k][keep].astype(float) for k in ("SAP_FLUX", "SAP_FLUX_ERR", "PDCSAP_FLUX"))
    n_cadences = len(d)
y = (sap / np.median(sap) - 1.0) * 1e6                # simple-aperture flux, ppm
y_pdc = (pdc / np.median(pdc) - 1.0) * 1e6            # SPOC co-trended flux, ppm (comparison only)

print(f"{t.size} of {n_cadences} cadences kept; BTJD {t[0]:.2f} to {t[-1]:.2f}")
for a, b in sippy.split_segments(t):
    print(f"  segment BTJD {t[a]:.2f} to {t[b - 1]:.2f} ({t[b - 1] - t[a]:.1f} d, {b - a} cadences)")
```

```text
18266 of 20076 cadences kept; BTJD 1325.30 to 1353.18
  segment BTJD 1325.30 to 1338.52 (13.2 d, 9409 cadences)
  segment BTJD 1339.66 to 1353.18 (13.5 d, 8857 cadences)
```

## A plain Lomb-Scargle spectrum

First the usual thing. The frequency axis is in µHz, as is usual for solar-like oscillations. sippy itself works with times in days (that is what `sippy.ramps` uses for the time constants of the ramps), so every frequency we give it is in cycles per day, and `UHZ_PER_CPD` in the code below converts between the two (1 cycle per day is 11.574 µHz). The vertical axis is power density in ppm² per µHz, the convention for solar-like oscillators: the squared amplitude times N Δt / 2, where Δt is the cadence in seconds. The grey line is the raw periodogram and the black line is the same smoothed over 20 µHz to show the background and the envelope.

```python
UHZ_PER_CPD = 1e6 / 86400.0                           # 1 cycle per day = 11.574 muHz
nu = np.arange(10.0, 2000.0, 0.1)                     # frequency grid in muHz (resolution 1/T = 0.41 muHz)
freqs = nu / UHZ_PER_CPD                              # the same grid in cycles per day, which is what sippy wants for t in days
PSD_SCALE = 0.5 * t.size * np.median(np.diff(t)) * 86400.0 * 1e-6   # N dt / 2 in s, per muHz: amplitude^2 -> ppm^2 / muHz

def ls_psd(t, y, f=freqs):
    power = LombScargle(t, y).power(f, normalization="psd", method="fast")
    return 4.0 * power / t.size * PSD_SCALE           # one-sided power density, ppm^2 per muHz

def smooth(x, width_uhz, step=0.1):
    k = np.ones(round(width_uhz / step) | 1)           # odd width, so the window is centred
    return np.convolve(x, k, mode="same") / np.convolve(np.ones_like(x), k, mode="same")   # edges normalized, not zero-padded

psd_sap = ls_psd(t, y)
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.loglog(nu, psd_sap, color="0.75", lw=0.3, label="Lomb-Scargle")
ax.loglog(nu, smooth(psd_sap, 20.0), color="0.1", lw=1.2, label="smoothed over 20 $\\mu$Hz")
ax.set(xlim=(10, 2000), ylim=(1, 3e3), xlabel=r"frequency [$\mu$Hz]", ylabel=r"power density [ppm$^2$ / $\mu$Hz]",
       title=r"$\nu$ Indi, sector 1: simple-aperture flux")
ax.legend(loc="lower left", fontsize=8)
plt.tight_layout()
plt.show()
```

![nu_indi_tests output 7.1](generated/nu_indi_tests_cell007_out01.png)

## The sippy fit

Now the same light curve through sippy. `load_spoc_cbvs` reads the eight SingleScale CBVs for the kept cadences, and `valid_cadences` checks that none of them is missing. `ramp_basis` adds exponential ramps with the four dwarf-star time constants for each segment, plus a step offset for the second segment (the first segment's offset would duplicate the mean), which makes nine columns here. The mean itself is fitted by `periodogram`. `combine_bases` joins the two into one basis, and `periodogram` fits a sinusoid and that whole basis jointly at every frequency. Nothing is subtracted beforehand and nothing is high-pass filtered.

SPOC's quoted flux errors are smaller than the real scatter, so we use a constant error equal to the point-to-point scatter of the SAP flux instead. The printout shows both, and that the amplitude spectrum well above the oscillations sits at the level that white noise of that size would give.

```python
cbv = sippy.load_spoc_cbvs(cbv_path, cadenceno=cadenceno)          # (n_cadences, 8) SingleScale vectors
assert valid_cadences(cbv, y).all(), "some cadences have no CBV values: mask them out in the cleaning cell"

step = np.diff(y)
sigma = np.full(t.size, 1.4826 * np.median(np.abs(step - np.median(step))) / np.sqrt(2.0))   # ppm
rb = sippy.ramp_basis(t, sigma, taus=sippy.DWARF_TAUS, fit_mean=True)
A, Lambda = sippy.combine_bases(cbv, None, rb)
pg = sippy.periodogram(t, y, sigma, freqs, basis=A, Lambda=Lambda, fit_mean=True)
psd_sippy = pg.amplitude**2 * PSD_SCALE

quiet = (nu > 1000) & (nu < 2000)                                  # well above the oscillations
print(f"basis: {cbv.shape[1]} CBVs + {len(rb.labels)} ramp/offset columns = {A.shape[1]}")
print(f"sigma {sigma[0]:.0f} ppm per cadence (SPOC quoted error: median {np.median(sap_err / np.median(sap)) * 1e6:.0f} ppm)")
print(f"median amplitude, 1000-2000 muHz: {np.median(pg.amplitude[quiet]):.2f} ppm; "
      f"white noise of this sigma: {2 * sigma[0] * np.sqrt(np.log(2) / t.size):.2f} ppm")
```

```text
basis: 8 CBVs + 9 ramp/offset columns = 17
sigma 124 ppm per cadence (SPOC quoted error: median 69 ppm)
median amplitude, 1000-2000 muHz: 1.46 ppm; white noise of this sigma: 1.52 ppm
```

## Three spectra of the envelope

Here are the three spectra zoomed on the oscillation envelope, each smoothed over 1 µHz: the Lomb-Scargle spectrum of the SAP flux, the Lomb-Scargle spectrum of SPOC's co-trended flux, and sippy's. Triangles at the top mark the 18 mode frequencies of Chaplin et al. (2020, their Table 1), coloured by angular degree ℓ. We compare frequencies here, not amplitudes: solar-like modes are excited stochastically and have finite lifetimes, so the power of a mode in one 27-day sector cannot be compared with a published amplitude. The strong peak at 338 µHz is cut off at the top of the plot so that the weaker modes can be seen.

```python
# Chaplin et al. (2020), Table 1: degree, frequency [muHz], 1-sigma [muHz].
PUB = [(2, 234.60, 0.18), (0, 238.52, 0.20), (0, 262.93, 0.18), (2, 284.62, 0.18), (0, 287.72, 0.13), (1, 295.81, 0.14),
       (1, 300.84, 0.11), (2, 310.10, 0.13), (1, 315.44, 0.19), (1, 323.41, 0.15), (2, 335.33, 0.07), (0, 338.38, 0.05),
       (1, 347.96, 0.11), (1, 353.98, 0.15), (2, 361.33, 0.11), (0, 363.70, 0.07), (1, 373.91, 0.15), (1, 380.39, 0.17)]
psd_pdc = ls_psd(t, y_pdc)
spectra = {"Lomb-Scargle, SAP flux": (psd_sap, "0.55"), "Lomb-Scargle, SPOC co-trended flux": (psd_pdc, "C1"),
           "sippy (CBVs + ramps)": (psd_sippy, "C0")}

fig, ax = plt.subplots(figsize=(11, 3.8))
for label, (psd, colour) in spectra.items():
    ax.plot(nu, smooth(psd, 1.0), color=colour, lw=0.9, label=label)
for degree, colour in ((0, "k"), (1, "C2"), (2, "C3")):
    f_deg = [f for l, f, _ in PUB if l == degree]
    ax.plot(f_deg, np.full(len(f_deg), 0.97), "v", color=colour, ms=5, transform=ax.get_xaxis_transform(), label=f"published $\\ell$ = {degree}")
ax.set(xlim=(200, 420), ylim=(0, 250), xlabel=r"frequency [$\mu$Hz]", ylabel=r"power density [ppm$^2$ / $\mu$Hz]",
       title=r"the oscillation envelope, smoothed over 1 $\mu$Hz (the peak at 338 $\mu$Hz runs off the top)")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
plt.tight_layout()
plt.show()
```

![nu_indi_tests output 11.1](generated/nu_indi_tests_cell011_out01.png)

## An échelle diagram

Solar-like modes of one degree are spaced by roughly the large separation Δν, so folding the spectrum on Δν puts each degree on a vertical ridge. We take Δν from a straight-line fit to the five published ℓ = 0 frequencies, fold the sippy spectrum on it, and overplot the published modes (squares for ℓ = 0, circles for ℓ = 1 and triangles for ℓ = 2). Each row of the image is one radial order. The colour scale is a clipped square root, so the weaker modes show up next to the strongest.

```python
from matplotlib.colors import PowerNorm
radial = np.array([f for l, f, _ in PUB if l == 0])
order = np.round(radial / 25.14).astype(int)                       # radial order, up to a constant
dnu_pub, offset = np.polyfit(order, radial, 1)                     # large separation from the published l = 0 modes
lo, hi = 200.0, 420.0
rows = np.arange(np.floor(lo / dnu_pub), np.ceil(hi / dnu_pub)) * dnu_pub
x = np.arange(0.0, dnu_pub, 0.1)
image = np.array([np.interp(r0 + x, nu, smooth(psd_sippy, 1.0)) for r0 in rows])

fig, ax = plt.subplots(figsize=(5.5, 5.5))
mesh = ax.pcolormesh(x, rows + dnu_pub / 2, image, cmap="Greys", shading="nearest", norm=PowerNorm(0.5, vmin=0, vmax=250))
fig.colorbar(mesh, ax=ax, label=r"power density [ppm$^2$ / $\mu$Hz], clipped at 250")
for (degree, marker), colour in zip(((0, "s"), (1, "o"), (2, "^")), ("C1", "C2", "C0")):
    f_deg = np.array([f for l, f, _ in PUB if l == degree])
    ax.plot(f_deg % dnu_pub, (np.floor(f_deg / dnu_pub) + 0.5) * dnu_pub, marker, mfc="none", color=colour, ms=9, label=f"$\\ell$ = {degree}")
ax.set(xlabel=rf"frequency modulo {dnu_pub:.2f} $\mu$Hz", ylabel=r"frequency at the centre of each row [$\mu$Hz]", ylim=(rows[0], rows[-1] + dnu_pub), xlim=(0, dnu_pub),
       title="echelle diagram of the sippy spectrum")
ax.legend(loc="lower right", fontsize=8)
plt.tight_layout()
plt.show()
```

![nu_indi_tests output 13.1](generated/nu_indi_tests_cell013_out01.png)

## The strongest modes in the three spectra

For a few numbers rather than a picture, we take the eight published modes with the most sippy power and report the highest peak within 0.5 µHz of each published frequency, in each of the three spectra. The grid spacing is 0.1 µHz, finer than the resolution of about 0.4 µHz (the inverse of the 27.9-day span), so these are peak positions on a grid, not fitted values with uncertainties.

```python
def peak_near(psd, f0, half=0.5):
    idx = np.flatnonzero(np.abs(nu - f0) <= half)
    return idx[np.argmax(psd[idx])]

rank = sorted(PUB, key=lambda m: -psd_sippy[peak_near(psd_sippy, m[1])])[:8]
print(f"{'l':>2} {'published':>14}   {'LS (SAP)':>9} {'LS (PDC)':>9} {'sippy':>9}   {'sippy power':>11}")
for degree, f0, err in sorted(rank, key=lambda m: m[1]):
    peaks = [nu[peak_near(p, f0)] for p in (psd_sap, psd_pdc, psd_sippy)]
    print(f"{degree:>2} {f0:8.2f} ± {err:4.2f}   {peaks[0]:9.2f} {peaks[1]:9.2f} {peaks[2]:9.2f}   {psd_sippy[peak_near(psd_sippy, f0)]:11.0f}")
print("frequencies in muHz, highest peak within 0.5 muHz of the published value; power in ppm^2 / muHz")
```

```text
 l      published    LS (SAP)  LS (PDC)     sippy   sippy power
 0   287.72 ± 0.13      287.70    287.70    287.70           161
 1   300.84 ± 0.11      300.80    300.80    300.80           196
 2   310.10 ± 0.13      310.10    310.10    310.10           169
 2   335.33 ± 0.07      335.30    335.30    335.30           383
 0   338.38 ± 0.05      338.40    338.40    338.40          1329
 1   347.96 ± 0.11      347.90    347.90    347.90           184
 0   363.70 ± 0.07      363.70    363.70    363.70           480
 1   380.39 ± 0.17      380.30    380.30    380.30           160
frequencies in muHz, highest peak within 0.5 muHz of the published value; power in ppm^2 / muHz
```

All three spectra put the peak of every one of these modes at the same frequency, to the 0.1 µHz grid, and each is within 0.09 µHz of the published value, which is inside the published 1σ uncertainty (0.05 to 0.17 µHz) for all eight. This is not an independent check: Chaplin et al. analysed the same sector, though from a light curve extracted by the TESS Asteroseismic Science Operations Centre pipeline and not from SPOC's SAP flux. What it does show is that the three treatments of the nuisance signals do not move the mode frequencies. The differences between the spectra are in the noise and in the power, not in where the peaks are. In the zoomed plot above, the SAP spectrum lies above the other two between the modes and at some of the peaks (the one near 301 µHz, for example), and the sippy and SPOC co-trended spectra are close to each other everywhere in the plot. The noise comparison at the end of the page puts numbers on that.

## The envelope and the large separation

Two numbers describe a solar-like oscillation spectrum as a whole: the frequency of maximum power, νmax, and the large separation Δν. For νmax we smooth the sippy power density over two large separations (about 50 µHz) and take the maximum between 100 and 600 µHz. The granulation background rises towards low frequency and pulls that maximum down, so we do it twice: on the power density as it is, and after subtracting a smooth background fitted to the spectrum outside the envelope (50 to 180 µHz and 500 to 2000 µHz). For Δν we fit a line to the sippy peak frequencies of the ℓ = 0 modes among the eight strongest. Using only these modes means that they are all clearly above the noise, but it also means the fit has three points, so no uncertainty is quoted. We compare with the Δν from all five published ℓ = 0 frequencies and with the ground-based value of Carrier et al. (2007, *A&A* 470, 1059; [doi:10.1051/0004-6361:20066901](https://doi.org/10.1051/0004-6361:20066901)). We do not compare νmax with a published value here, so treat the two νmax numbers as a statement about this spectrum and a measure of how much the background matters.

```python
def gaussian_smooth(x, fwhm_uhz, step=0.1):
    k = np.arange(-4 * fwhm_uhz, 4 * fwhm_uhz + step, step)
    kern = np.exp(-0.5 * (k / (fwhm_uhz / 2.355)) ** 2)
    return np.convolve(x, kern, mode="same") / np.convolve(np.ones_like(x), kern, mode="same")

off = ((nu > 50) & (nu < 180)) | ((nu > 500) & (nu < 2000))        # frequencies away from the envelope
smooth_psd = smooth(psd_sippy, 5.0)
coef = np.polyfit(np.log(nu[off]), np.log(smooth_psd[off]), 2)      # smooth background: a quadratic in log-log
background = np.exp(np.polyval(coef, np.log(nu)))
sel = (nu > 100) & (nu < 600)
env_total = gaussian_smooth(psd_sippy, 2.0 * dnu_pub)               # envelope: smooth over about two large separations
env_excess = gaussian_smooth(psd_sippy - background, 2.0 * dnu_pub)
numax_total, numax = nu[sel][np.argmax(env_total[sel])], nu[sel][np.argmax(env_excess[sel])]

strong0 = np.array([f for l, f, _ in rank if l == 0])               # published l = 0 modes among the eight strongest
n0 = np.round((strong0 - offset) / dnu_pub).astype(int)      # radial orders on the same numbering as before
peaks_l0 = np.array([nu[peak_near(psd_sippy, f)] for f in strong0])  # the sippy peak for each
slope, intercept = np.polyfit(n0, peaks_l0, 1)
print(f"maximum of the smoothed power density, smoothed over {2 * dnu_pub:.0f} muHz: {numax_total:.0f} muHz")
print(f"maximum of the smoothed excess over a fitted background: {numax:.0f} muHz")
print(f"large separation from the {strong0.size} strongest sippy l = 0 peaks (orders {n0.min()}-{n0.max()}): {slope:.2f} muHz")
print(f"large separation from all five published l = 0 frequencies: {dnu_pub:.2f} muHz")
print("Carrier et al. (2007), ground-based radial velocities: 25.14 +/- 0.09 muHz")
```

```text
maximum of the smoothed power density, smoothed over 50 muHz: 342 muHz
maximum of the smoothed excess over a fitted background: 342 muHz
large separation from the 3 strongest sippy l = 0 peaks (orders 11-14): 25.34 muHz
large separation from all five published l = 0 frequencies: 25.08 muHz
Carrier et al. (2007), ground-based radial velocities: 25.14 +/- 0.09 muHz
```

## How significant are the peaks?

`calibrate_null` simulates white noise with the same sampling and the same basis, and gives the level that the highest peak anywhere in the band exceeds only 1% of the time. The oscillations sit on a background that is far from white (the spectrum rises towards low frequency), so we divide the sippy statistic `z` by its running median over 100 µHz, which turns it into a ratio to the local noise. The same operation is applied to each of the 500 simulated noise light curves, and the threshold is the 99th percentile of the highest ratio each one reaches in 200 to 500 µHz. Both are filtered on 150 to 550 µHz, so the running median has no reflected edges. We then count the local maxima above the level and ask which of them are published modes.

```python
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

pad = (nu >= 150.0) & (nu <= 550.0)                                  # work on a wider band so the filter has no reflected edges
band = (nu[pad] >= 200.0) & (nu[pad] <= 500.0)
win = round(100.0 / 0.1)
def studentize(z):                                                    # ratio to the local noise level, along the last axis
    size = (win,) if z.ndim == 1 else (1, win)
    return z / (median_filter(z, size=size, mode="nearest") / (2.0 * np.log(2.0)))

z_norm = studentize(pg.z[pad])[band]
cal = sippy.calibrate_null(t, sigma, freqs[pad], basis=A, Lambda=Lambda, n_sim=500, seed=0)
z_min = float(np.quantile(studentize(cal.z)[:, band].max(axis=1), 0.99))   # the same operator applied to every noise draw

pk = find_peaks(z_norm, height=z_min)[0]
nu_pk, z_pk = nu[pad][band][pk], z_norm[pk]
found = [(l, f, err) for l, f, err in PUB if np.min(np.abs(nu_pk - f)) <= 0.5]
missed = [f for l, f, err in PUB if np.min(np.abs(nu_pk - f)) > 0.5]
extra = [f for f in nu_pk if np.min([abs(f - g) for _, g, _ in PUB]) > 0.5]
print(f"family-wise 1% level: z/background > {z_min:.1f}; {pk.size} local maxima above it in 200-500 muHz")
print(f"{len(found)} of the {len(PUB)} published modes have one within 0.5 muHz; not found: {missed}")
print(f"{len(extra)} other peaks above the level, at (muHz): " + ", ".join(f"{f:.1f}" for f in extra))
```

```text
family-wise 1% level: z/background > 24.9; 9 local maxima above it in 200-500 muHz
9 of the 18 published modes have one within 0.5 muHz; not found: [234.6, 238.52, 262.93, 284.62, 295.81, 315.44, 323.41, 353.98, 373.91]
0 other peaks above the level, at (muHz):
```

Nine peaks pass a blind-search threshold in this band, and every one of them is within 0.5 µHz of a published mode. No peak above the level lies away from the published list. Half of the published modes are below the threshold. That is not a contradiction: the level is for a search over 300 µHz with no prior knowledge of where modes are, and a mode at a known frequency can be accepted at a lower level. It does show that, in one sector and at this threshold, sippy recovers the strongest modes and leaves the rest to a fit that uses the mode list.

The last diagnostic is the leverage, which is the fraction of a sinusoid's signal that survives marginalizing the nuisance basis, at each frequency.

```python
grid = np.geomspace(0.5, 2000.0, 300)                              # muHz, down to about 1 / T
lev = sippy.periodogram(t, y, sigma, grid / UHZ_PER_CPD, basis=A, Lambda=Lambda, fit_mean=True).leverage
fig, ax = plt.subplots(figsize=(9, 3.0))
ax.plot(grid, lev, color="C0")
ax.axvspan(235, 380, color="C1", alpha=0.15, label="published modes (235-380 $\\mu$Hz)")
ax.set(xscale="log", xlim=(0.5, 2000), ylim=(0, 1.05), xlabel=r"frequency [$\mu$Hz]", ylabel="leverage",
       title=f"leverage: {lev[grid < 1].min():.2f} at 0.5 $\\mu$Hz, above {lev[grid > 200].min():.3f} for 200-2000 $\\mu$Hz")
ax.legend(loc="lower right", fontsize=8)
plt.show()
```

![nu_indi_tests output 22.1](generated/nu_indi_tests_cell022_out01.png)

Read the leverage as a measure of how much sippy can know at a given frequency. At 1 it means that the CBVs and ramps cannot imitate a sinusoid at that frequency, so nothing is lost by fitting them jointly. Near 0 it means they can, and the fit has little to say there. Here the leverage is about 0.01 at 0.5 µHz, is above 0.9 by roughly 10 µHz, and is above 0.998 from 200 µHz upwards, so across the oscillation band the nuisance terms are not competing with the modes. This is also why the joint fit and a plain spectrum put the mode frequencies in the same place.

## Does smoothing the CBVs help?

The raw SPOC CBVs contain high-frequency noise of their own, which a fit can feed into the spectrum. `smooth_basis` smooths each vector over three hours. Whether that helps depends on the star, so we measure it: the median power density in the mode band (250 to 420 µHz) and in a quiet band well above the modes (1000 to 2000 µHz), for the four spectra.

```python
smooth_cbv = sippy.smooth_basis(t, cbv)                              # 3-hour Savitzky-Golay, per segment
A_smooth, Lambda_smooth = sippy.combine_bases(smooth_cbv, None, rb)
bands = [(250.0, 420.0), (1000.0, 2000.0)]
grids = [np.arange(lo, hi, 0.1) for lo, hi in bands]
def sippy_psd(basis, lam):
    return lambda g: sippy.periodogram(t, y, sigma, g / UHZ_PER_CPD, basis=basis, Lambda=lam).amplitude ** 2 * PSD_SCALE
methods = {"Lomb-Scargle, SAP flux": lambda g: ls_psd(t, y, g / UHZ_PER_CPD),
        "Lomb-Scargle, SPOC co-trended": lambda g: ls_psd(t, y_pdc, g / UHZ_PER_CPD),
        "sippy, raw CBVs": sippy_psd(A, Lambda),
        "sippy, smoothed CBVs": sippy_psd(A_smooth, Lambda_smooth)}
lines = [f"median power density [ppm^2/muHz]:{'250-420 muHz':>14}{'1000-2000 muHz':>16}"]
for label, psd in methods.items():
    lines.append(f"{label:<33}" + "".join(f"{np.median(psd(g)):>{w}.2f}" for g, w in zip(grids, (14, 16))))
print("\n".join(lines))
```

```text
median power density [ppm^2/muHz]:  250-420 muHz  1000-2000 muHz
Lomb-Scargle, SAP flux                    12.20            3.90
Lomb-Scargle, SPOC co-trended              7.76            1.98
sippy, raw CBVs                            7.80            2.35
sippy, smoothed CBVs                       9.20            3.19
```

## Summary

On sector 1 of ν Indi, sippy recovers the oscillation envelope, with a maximum near 342 µHz (with or without a fitted background subtracted first), and the same mode frequencies as a plain Lomb-Scargle spectrum and as SPOC's co-trended flux, all within the published uncertainties for the eight strongest modes. The échelle diagram shows the ℓ = 0 and ℓ = 2 ridges in the strongest orders; the ℓ = 1 modes do not line up, which is expected for a star whose dipole modes are mixed. Δν from the three strongest sippy ℓ = 0 peaks is 25.34 µHz, from all five published ℓ = 0 frequencies it is 25.08 µHz, and Carrier et al. give 25.14 ± 0.09 µHz: Δν is not constant across the envelope, so these differ by more than a fit error would suggest.

On noise, the joint fit with the raw CBVs and ramps and SPOC's own co-trended flux agree in the mode band (7.80 and 7.76 ppm²/µHz, against 12.20 for the SAP flux alone). Above the modes SPOC's flux is quieter (1.98 against 2.35), so on this star sippy matches SPOC's co-trending and does not beat it. Smoothing the CBVs made both bands noisier (9.20 and 3.19), so for ν Indi the raw vectors are the better choice. That is a per-star measurement, not a default: for another star, repeat the last cell and let it decide.

To use another star, change `TIC` and `SECTOR`; try `GIANT_TAUS`, the other set of ramp time constants in `ramp_basis`, if the ramps look different; replace the published list `PUB`, the frequency range and the bands used for the noise comparison; and drop the échelle cell if there is no known Δν. The limits are these. One sector gives a frequency resolution of about 0.4 µHz, and no information on mode lifetimes, so amplitudes should not be compared with published ones. The error is a single constant for all cadences. `calibrate_null` assumes white noise, which is why the statistic was divided by a local background here. The page does not fit the modes, so no frequency uncertainties come from sippy, and the threshold is a blind-search one. No running-median high-pass filter was used at any point: such a filter changes the amplitudes of signals above its cut-off, which is the opposite of what a spectrum of modes needs.
