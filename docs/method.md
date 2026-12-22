# Method

## The model

The data are a light curve $y$ of $N$ cadences at times $t$, with white noise of covariance
$C = \mathrm{diag}(\sigma^2)$. At each test frequency $\nu$ the model is

$$
y = H(\nu)\,a + A\,w + n, \qquad H = [\cos 2\pi\nu t,\ \sin 2\pi\nu t],
\qquad w \sim \mathcal{N}(0, \Lambda), \qquad n \sim \mathcal{N}(0, C),
$$

where $A$ is the $(N, K)$ nuisance basis and $\Lambda$ the prior covariance of its coefficients.
With `fit_mean=True` a constant column is always added to the nuisance terms, with an
infinite-variance (flat) prior. Marginalising over $w$ gives the covariance
$K = C + A \Lambda A^\top$. With $B = \Lambda^{-1} + A^\top C^{-1} A$ (the entries of
$\Lambda^{-1}$ are 0 for flat columns), factored once by Cholesky, the Woodbury identity gives

$$
K^{-1} = C^{-1} - C^{-1} A B^{-1} A^\top C^{-1},
$$

and at each frequency

$$
G = H^\top K^{-1} H \ (2\times 2), \qquad g = H^\top K^{-1} y, \qquad
\hat a = G^{-1} g, \qquad S = G^{-1}, \qquad z = \hat a^\top G\, \hat a .
$$

`Periodogram.amplitude` is $|\hat a|$ (`hypot` of the cosine and sine coefficients),
`Periodogram.cov` is $S$, and `Periodogram.z` is $z$, the improvement in $\chi^2$ from adding the
sinusoid ($\chi^2$ with 2 degrees of freedom under a correct null). The computation uses JAX in
64-bit precision, vectorised over frequency in chunks.

Two limits:

* `Lambda=None`: flat priors on every column. This is the Angus, Foreman-Mackey & Johnson (2016,
  arXiv:1505.07105) limit (joint least squares with the basis).
* A finite `Lambda` (a diagonal vector, or a full matrix): the Gaussian-prior marginalisation of
  Luger, Foreman-Mackey & Hogg (2017, arXiv:1710.11136). `lambda_from_coefficients` sets a diagonal `Lambda` from an ensemble of
  coefficient vectors by robust scatter.

With no basis and a flat mean, the result is the floating-mean (generalised) Lomb-Scargle
periodogram.

## Leverage

The leverage is $\eta(\nu) = \det G / \det G_0$, where $G_0$ is the same $2\times 2$ block
without the basis (with only the constant marginalised when `fit_mean=True`, with nothing
marginalised when `fit_mean=False`), so $0 \le \eta \le 1$ up to rounding. It is 0 only where the sinusoid lies
in the span of flat-prior basis columns; there `periodogram` does not raise, `cov` is huge or
infinite and `amplitude` is meaningless. It is the fraction of the sinusoid's
information that survives marginalisation at that frequency: 1 means no loss of sensitivity; near
0 means the basis can absorb a sinusoid there, so a non-detection means little. It is reported
with every spectrum.

## Null calibration

`calibrate_null` passes simulated noise (white by default, or draws from a sampler you supply)
through the same operator, giving the empirical distribution of $z$ (false-alarm levels, from
`NullCalibration.fap_level`) and a power-density convention `psd_scale` $= N\,\Delta t / 2$, the
one-sided density of white noise, with $\Delta t$ the median cadence. This is a convention, **not
Parseval's theorem**: the operator is not unitary, and `noise_amp2()` gives the actual noise floor.
`systematics_curve` gives the posterior-mean systematics $A \hat w$ at zero signal, for plotting
only.

## Building a basis

* `load_spoc_cbvs(path, ...)`: TESS SPOC CBV FITS files (SingleScale, MultiScale, Spike) onto a
  cadence grid.
* `build_basis(flux, mask, k)`: Huber-weighted EM-PCA with missing cadences on an
  `(n_star, n_cad)` matrix.
* `screen_variables(...)`: an iterative screen (Lomb-Scargle peak S/N, excess scatter against the
  ensemble trend, high-band excess), after removing a few common modes on each pass. It raises
  `ValueError` unless the ensemble has more stars than `n_modes`.
* `choose_k(...)`: the number of vectors $K$ by cross-validation over held-out stars, with the
  one-standard-error rule.
* `build_basis_from_k2sc(stars, k, input)`: the same from per-star k2sc outputs (next section).
* `smooth_basis(t, vectors, ...)`: an optional Savitzky-Golay low-pass filter of the basis vectors
  within each gap-free segment (see [Smoothing basis vectors](choosing-a-basis.md#smoothing-basis-vectors) for when it helps and when it hurts).

## The k2sc inputs

`build_basis(flux, mask, k)` takes any `(n_star, n_cad)` matrix. The entry point for real data is
`build_basis_from_k2sc(stars, k=8, input="k2sc_corrected")`, which takes one `K2scStar` per
ensemble star (cadence number, time, flux, the k2sc position component `tr_position`, the k2sc
time-trend component `tr_time`, quality), aligns the stars by cadence number (stars may have
dropped different cadences), and builds the basis from relative flux. `input` is:

* `"k2sc_corrected"` (**default**): flux minus the position component (its median removed); the
  time trend is kept.
* `"k2sc_trend"`: the k2sc time-trend component alone, offered for slow trends.
* `"raw"`: the SAP flux as given, with no k2sc component. SPOC CBVs (`load_spoc_cbvs`) remain an
  alternative basis.

Why the default: on the one field tested (TESS sector 20, camera 1 CCD 4; 25 held-out stars whose
own k2sc position correction was applied; 8 vectors), the held-out residual relative to no
correction, at 1 d / 85 µHz / 1000 µHz (lower is better), was

| basis input | 1 d | 85 µHz | 1000 µHz |
|---|---|---|---|
| k2sc position-corrected flux | 0.38 | 0.63 | 0.85 |
| k2sc time trend | 0.31 | 0.97 | 0.99 |
| raw SAP | 0.48 | 0.73 | 0.86 |
| SPOC single-scale CBVs | 0.35 | 0.80 | 0.86 |

The corrected flux is best at 85 and 1000 µHz and third at 1 d, where the time trend and SPOC are
lower. This is one field and one test: it is the evidence for a default, not a general result. The
table in the next section is an earlier scoping on the same field with a different target and
vector counts, where the k2sc bases did not beat raw SAP; the two are not directly comparable.

k2sc is **not a dependency** and is imported only by `run_k2sc`. k2sc v2 (branch `v2-dev`) needs
about 17 GB and a minute per star, so it cannot run in CI or on a laptop's quick tier; give it TESS
`POS_CORR1` / `POS_CORR2` as its position inputs `x`, `y` (not per-star centroids). The tests build
synthetic components and never call k2sc, so **the real k2sc call is untested**.

Missing data follow the package convention: non-finite cadences (or quality != 0) are missing for
that star only and get zero weight; `K2scBasis.frac_valid` reports each star's coverage (use
`screen_variables` or your own cut). A star with no valid cadence at all raises `ValueError`. Grid
cadences no star has are NaN in `K2scBasis.vectors`, as `load_spoc_cbvs` does for gaps, so
`sippy.spoc.valid_cadences` drops them. `K2scStar.success` records k2sc's GP convergence flag;
unconverged stars trigger a warning and are kept (`K2scBasis.converged`).

## Earlier scoping result (TESS sector 20, camera 1, CCD 4)

170 stars of Tmag 8.5–11.5 (138 quiet after screening; 25 held out). Held-out residual scatter
relative to no correction, at 1 h / 1 d / 85 µHz / 1000 µHz (lower is better):

| basis | 1 h | 1 d | 85 µHz | 1000 µHz |
|---|---|---|---|---|
| k2sc time trend (K=8) | 0.29 | 0.19 | 0.72 | 0.92 |
| k2sc position-corrected flux (K=14) | 0.26 | 0.17 | 0.58 | 1.01 |
| raw-SAP ensemble (K=15) | 0.24 | 0.15 | 0.35 | 0.77 |
| SPOC single-scale CBVs (8) | 0.25 | 0.18 | 0.72 | 0.78 |
| SPOC multi-scale + spike (14) | 0.25 | 0.14 | 0.61 | 0.68 |

The k2sc-derived bases did not beat the raw-SAP or SPOC bases there. Caveats: the test stars' own
SAP flux was the target, and k2sc was fed the spacecraft pointing proxy `POS_CORR` rather than
per-star centroids. The sinusoid leverage was at least 0.97 above 20 µHz for every basis and fell
towards 0 below about 1 µHz.
