<!-- AUTO-GENERATED FROM docs/notebooks/example.ipynb by docs/scripts/sync_docs.py. -->
# A marginalised periodogram in five cells

This page shows the main use of sippy: computing the spectrum of a light curve while fitting a
basis of systematics *at the same time* as each test sinusoid, instead of subtracting the
systematics first. Everything is synthetic, so it runs in about half a minute with no download.

We make a 27-day, 2-minute-cadence light curve with a one-day gap in the middle, a few slow
systematic trends that are shared with a small basis, an exponential ramp after the gap, white
noise, and a comb of solar-like oscillation modes. We then compare a plain Lomb-Scargle spectrum
with the sippy spectrum, and look at the leverage, which tells you at which frequencies the
sippy spectrum can be trusted. You should come away knowing how to call `sippy.periodogram`
with a basis and a ramp basis, and how to read the leverage.

To keep the effect visible, the star here is a low-luminosity red giant with
$\nu_\mathrm{max} = 60\,\mu$Hz and $\Delta\nu = 6\,\mu$Hz, where slow systematics leak
most strongly. The modes are coherent sinusoids with random phases, not stochastically excited,
and the noise is white; sippy's noise model is white (`sigma` per cadence) in this version.

```python
import numpy as np
import matplotlib.pyplot as plt
import sippy

rng = np.random.default_rng(42)
UHZ_PER_CPD = 1e6 / 86400.0                 # 1 cycle per day = 11.57 muHz

# Time in days, 2-minute cadence, with a gap from day 13.2 to 14.4.
t = np.arange(0.0, 27.0, 2.0 / 1440.0)
t = t[(t < 13.2) | (t > 14.4)]

# Four slow trends: these columns are the basis we will give to sippy.
x = (t - t.mean()) / np.ptp(t)
basis = np.column_stack([x, x**2 - np.mean(x**2), np.sin(2 * np.pi * t / 9.0), np.cos(2 * np.pi * t / 4.3)])
systematics = basis @ np.array([6000.0, 3000.0, 2500.0, 1500.0])        # ppm
ramp = np.where(t > 14.4, -4000.0 * np.exp(-(t - 14.4) / 0.2), 0.0)      # ppm, after the gap

# A comb of l = 0, 1, 2 modes under a Gaussian envelope (frequencies in muHz).
numax, dnu, eps = 60.0, 6.0, 1.0
nu_modes, amp_modes = [], []
for n in range(4, 16):
    for offset, visibility in ((0.0, 1.0), (0.5, 1.5), (-0.12, 0.6)):   # l = 0, 1, 2
        nu = dnu * (n + eps + offset)
        nu_modes.append(nu)
        amp_modes.append(30.0 * visibility * np.exp(-0.5 * ((nu - numax) / 15.0) ** 2))
nu_modes, amp_modes = np.array(nu_modes), np.array(amp_modes)
keep = amp_modes > 3.0
nu_modes, amp_modes = nu_modes[keep], amp_modes[keep]
phases = rng.uniform(0.0, 2 * np.pi, nu_modes.size)
modes = (amp_modes * np.cos(2 * np.pi * (nu_modes / UHZ_PER_CPD) * t[:, None] + phases)).sum(axis=1)

sigma = 200.0                                                            # ppm per cadence
y = systematics + ramp + modes + rng.normal(0.0, sigma, t.size)

fig, ax = plt.subplots(figsize=(9, 3.2))
ax.plot(t, y, ".", ms=1, color="0.6", label="light curve")
for i, part in enumerate((t < 13.5, t > 14.0)):          # one line per segment, not across the gap
    ax.plot(t[part], (systematics + ramp)[part], color="C3", lw=1.2,
            label="injected systematics and ramp" if i == 0 else None)
ax.set(xlabel="time [d]", ylabel="relative flux [ppm]",
       title=f"{t.size} cadences, {nu_modes.size} modes injected around {numax:.0f} $\\mu$Hz")
ax.legend(loc="lower right", fontsize=8)
plt.show()
```

![example output 2.1](generated/example_cell002_out01.png)

Next we build the nuisance terms. The four trend columns are what a real analysis would take
from quiet stars on the same CCD (`sippy.build_basis`) or from the SPOC cotrending basis vectors
(`sippy.load_spoc_cbvs`); here they are given. `sippy.ramp_basis` finds the gap from the
timestamps and adds decaying exponentials anchored at the start of each segment, plus a step
offset for the second segment, each with a weak Gaussian prior. The star is a giant, so we use the
shorter preset time constants, `sippy.GIANT_TAUS` (0.08 and 0.25 d); `sippy.DWARF_TAUS` adds
0.8- and 2-day exponentials, which cost more sensitivity at the lowest frequencies. Both presets
were chosen on a handful of stars. `sippy.combine_bases` stacks
the two: the trend columns get flat priors (prior variance `inf`) and the ramp columns keep their
own prior variances. Time is in days, so the frequencies we pass to `sippy.periodogram` must be
in cycles per day; we work in $\mu$Hz and convert.

```python
rb = sippy.ramp_basis(t, sigma, taus=sippy.GIANT_TAUS, fit_mean=True)
A, Lambda = sippy.combine_bases(basis, None, rb)

f_uhz = np.arange(2.0, 200.0, 0.1)          # frequency grid in muHz
freqs = f_uhz / UHZ_PER_CPD                  # ... and in cycles per day, to match t

print(f"segments found by ramp_basis: {rb.segments}")
print(f"ramp columns: {', '.join(rb.labels)}")
print(f"nuisance basis A: {A.shape[1]} columns; prior variances: "
      f"{np.isinf(Lambda).sum()} flat, {np.isfinite(Lambda).sum()} finite")
```

```text
segments found by ramp_basis: ((0, 9504), (9504, 18575))
ramp columns: exp:seg0:tau0.08, exp:seg0:tau0.25, exp:seg1:tau0.08, exp:seg1:tau0.25, offset:seg1
nuisance basis A: 9 columns; prior variances: 4 flat, 5 finite
```

Now the two spectra. With no basis, `sippy.periodogram` is the floating-mean (generalised)
Lomb-Scargle periodogram: a sinusoid plus a constant fitted at each frequency. With
`basis=A, Lambda=Lambda`, the sinusoid, the constant, the four trends and the ramp terms are
fitted together at every frequency, so a trend cannot soak up power that belongs to a mode
unless the two really are indistinguishable. Both return an amplitude spectrum in the units of
`y` (here ppm). As a check, we compare the mean amplitude well above the modes with the level
expected from white noise alone, $\sigma\sqrt{\pi/N}$.

```python
lomb_scargle = sippy.periodogram(t, y, sigma, freqs)
marginalised = sippy.periodogram(t, y, sigma, freqs, basis=A, Lambda=Lambda)

band = f_uhz > 120.0
print(f"mean amplitude, 120-200 muHz:")
print(f"  Lomb-Scargle      {lomb_scargle.amplitude[band].mean():6.2f} ppm")
print(f"  sippy             {marginalised.amplitude[band].mean():6.2f} ppm")
print(f"  white noise only  {sigma * np.sqrt(np.pi / t.size):6.2f} ppm")
```

```text
mean amplitude, 120-200 muHz:
  Lomb-Scargle        6.73 ppm
  sippy               2.50 ppm
  white noise only    2.60 ppm
```

The figure below overlays the two spectra, with the injected mode frequencies marked by grey
ticks along the top. On the left, over the whole grid, the Lomb-Scargle spectrum is dominated
by power leaking from the trends, the gap and the ramp, which rises steeply towards low
frequency. On the right, zoomed onto the modes, the sippy spectrum sits on the white-noise
floor and the comb stands out from it, while in the Lomb-Scargle spectrum the comb sits on a
background of leaked power.

```python
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.2, 1]})
for ax in (ax1, ax2):
    ax.plot(f_uhz, lomb_scargle.amplitude, color="0.55", lw=0.7, label="Lomb-Scargle")
    ax.plot(f_uhz, marginalised.amplitude, color="C0", lw=0.7, label="sippy (basis + ramps)")
    ax.plot(nu_modes, np.full(nu_modes.size, 0.97), "|", color="k", ms=8,
            transform=ax.get_xaxis_transform(), label="injected modes")
    ax.set_xlabel(r"frequency [$\mu$Hz]")
ax1.set(xscale="log", yscale="log", ylabel="amplitude [ppm]", title="whole grid")
ax2.set(xlim=(25.0, 100.0), ylim=(0.0, 60.0), title="around $\\nu_\\mathrm{max}$")
ax1.legend(loc="lower left", fontsize=8)
plt.tight_layout()
plt.show()
```

![example output 8.1](generated/example_cell008_out01.png)

Finally, the leverage. It is the fraction of the information about a sinusoid at each frequency
that survives fitting the nuisance basis: where it is close to 1, the sippy spectrum is as
sensitive as a plain periodogram; where it falls towards 0, the basis can absorb a sinusoid at
that frequency, so neither a peak nor the absence of one means much there. Here it is above 0.98
over the modes and falls towards zero near 2.7 $\mu$Hz, the frequency of the 4.3-day trend in
the basis. The peak in the sippy amplitude there is not leaked trend: that trend is a basis column
with a flat prior, so it is fitted out exactly. It is noise, amplified because a sinusoid at that
frequency is almost indistinguishable from the column, so the uncertainty of its amplitude
(`cov`) becomes very large. The statistic `z` weights the fit by that uncertainty and is only
modestly raised there (see the title), unlike the amplitude. Read the amplitude only where the
leverage is high.

```python
i = np.argmin(marginalised.leverage)
fig, ax = plt.subplots(figsize=(9, 3.0))
ax.plot(f_uhz, marginalised.leverage, color="C0")
ax.axvspan(nu_modes.min(), nu_modes.max(), color="C1", alpha=0.15, label="injected modes")
ax.set(xscale="log", ylim=(0.0, 1.05), xlabel=r"frequency [$\mu$Hz]", ylabel="leverage",
       title=(f"lowest leverage {marginalised.leverage[i]:.3f} at {f_uhz[i]:.1f} $\\mu$Hz: amplitude "
              f"{marginalised.amplitude[i]:.0f} ppm, z = {marginalised.z[i]:.1f} (median z {np.median(marginalised.z):.1f})"))
ax.legend(loc="lower right", fontsize=8)
plt.show()
```

![example output 10.1](generated/example_cell010_out01.png)

In summary: `sippy.periodogram` takes the light curve, its per-cadence uncertainty, a frequency
grid in the inverse of the time unit, and a nuisance basis with prior variances, and fits all of
them together with each test sinusoid. Here that removed the leakage from slow trends, a gap and
a ramp that dominates the Lomb-Scargle spectrum at low frequency, without subtracting anything
from the light curve first, and the leverage showed where the result can and cannot be trusted.
For false-alarm levels, use `sippy.calibrate_null`, which passes simulated noise through the
same fit; see the [API reference](api.md).
