<!-- AUTO-GENERATED FROM docs/notebooks/example.ipynb by docs/scripts/sync_docs.py. -->
# A synthetic example

This example shows the one idea behind sippy with data we make ourselves, so it needs no download and runs in seconds. Trends are not subtracted first: they are fitted together with each test sinusoid.

## 1. A light curve

We make 27 days of 2-minute data: two trends (a sawtooth that jumps every 2.7 days, and a slow drift), five oscillation modes between 68 and 92 µHz with amplitudes of 20 to 50 ppm, and white noise of 200 ppm. Real co-trending vectors play the part of `trends`; here we know their shapes exactly, which is the easy case.

```python
import matplotlib.pyplot as plt
import numpy as np
import sippy

rng = np.random.default_rng(1)
t = np.arange(0, 27, 2 / 1440)                                       # days
trends = np.column_stack([(t % 2.7) / 2.7, (t / 27) ** 2])           # sawtooth and drift
modes = np.array([68.0, 74.0, 80.0, 86.0, 92.0])                     # µHz
waves = np.sin(2 * np.pi * modes / 11.574 * t[:, None] + rng.uniform(0, 2 * np.pi, 5))
y = trends @ [3000, 2000] + waves @ [20, 35, 50, 35, 20] + rng.normal(0, 200, t.size)    # ppm
plt.figure(figsize=(9, 2.8))
plt.plot(t, y, ".", ms=1)
plt.xlabel("time [days]")
plt.ylabel("flux [ppm]")
plt.show()
```

![example output 3.1](generated/example_cell003_out01.png)

The trends are far larger than the modes, which cannot be seen by eye.

## 2. Two spectra

We compute the spectrum twice: without a basis (a plain Lomb-Scargle spectrum), and with the two trends as the basis. Times are in days, so frequencies go to sippy in cycles per day (1 cycle per day is 11.574 µHz).

```python
f = np.arange(1.0, 150.0, 0.1)                                        # µHz
plain = sippy.periodogram(t, y, 200, f / 11.574)
fitted = sippy.periodogram(t, y, 200, f / 11.574, basis=trends)

fig, axes = plt.subplots(2, 1, figsize=(9, 4.5), sharex=True, sharey=True)
for ax, pg, name in zip(axes, [plain, fitted], ["plain Lomb-Scargle", "sippy, fitting the trends"]):
    ax.plot(f, pg.amplitude, lw=0.7)
    ax.plot(modes, np.full(5, 75), "kv", ms=5)                        # where we put the modes
    ax.set(xlim=(30, 120), ylim=(0, 80), ylabel="amplitude [ppm]", title=name)
axes[1].set_xlabel("frequency [µHz]")
plt.tight_layout()
plt.show()
```

![example output 5.1](generated/example_cell005_out01.png)

The triangles mark the five modes we put in. In the plain spectrum they are buried among the regularly spaced peaks of the sawtooth, which repeats every 2.7 days and so puts power at every multiple of 4.3 µHz. In the sippy spectrum those peaks are gone and the five modes stand out from the noise.

## 3. The leverage

The *leverage* says how much of a sinusoid survives fitting the basis, at each frequency. At 1 nothing is lost. Near 0 the basis can imitate the sinusoid, so neither a peak nor its absence means much.

```python
plt.figure(figsize=(9, 2.8))
plt.semilogx(f, fitted.leverage)
plt.xlabel("frequency [µHz]")
plt.ylabel("leverage")
plt.ylim(0, 1.05)
plt.show()
```

![example output 7.1](generated/example_cell007_out01.png)

The dips are at the frequencies where the trends themselves have most of their power: the first at 4.3 µHz, where the sawtooth repeats. Over the modes the leverage is close to 1. Next, try the same on a real star in the [ν Indi tutorial](nu_indi.md).
