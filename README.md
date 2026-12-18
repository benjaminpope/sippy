# cbvpgram (placeholder name; FIRST VERSION; local only, no remote)

A periodogram that analytically marginalises over a common-mode systematics basis, for
photometry of very bright stars (halo photometry) where the light curve cannot be detrended
safely before the frequency analysis. **The product is the periodogram, not a corrected light
curve.** The basis comes from quiet, unsaturated stars on the same CCD; there is no smooth dictionary.

## Maths

Data `y` (N,), noise `C = diag(sigma^2)`. Model `y = H(nu) a + A w + n`, with
`H = [cos 2 pi nu t, sin 2 pi nu t]`, basis `A` (N, K), `w ~ N(0, Lambda)`, `n ~ N(0, C)`.
With `fit_mean=True` a constant column is always among the nuisance terms, with an infinite-variance
(flat) prior. `K_cov = C + A Lambda A^T`. Woodbury: `B = Lambda^-1 + A^T C^-1 A` (entries of
`Lambda^-1` are 0 for flat columns), factored once by Cholesky; per frequency
`G = H^T K^-1 H` (2x2), `g = H^T K^-1 y`, `a_hat = G^-1 g`, `S = G^-1`,
`z = a_hat^T G a_hat` (Delta chi^2, 2 dof under a correct null), amplitude `= hypot(a_hat)`.
Evaluated with jax (x64), vectorised over frequency in chunks.

Two limits:
* `Lambda=None`: flat priors on every column. This is the Angus, Foreman-Mackey & Johnson (2016,
  arXiv:1505.07105) limit (joint least squares with the basis).
* finite `Lambda` (diagonal vector, or full matrix): the Gaussian-prior marginalisation of Luger et
  al. (2017). `lambda_from_coefficients` sets a diagonal Lambda from an ensemble of coefficient
  vectors by robust scatter. No basis and flat mean gives the floating-mean (generalised) Lomb-Scargle.

**Leverage** `eta(nu) = det G / det G0`, where `G0` is the same 2x2 block with only the constant
marginalised. `0 < eta <= 1`; it is the fraction of the sinusoid's information that survives
marginalisation at that frequency (1 = no sensitivity cost; near 0 = the basis can absorb a
sinusoid there, so a non-detection means little). It is reported with every spectrum.

Null calibration: `calibrate_null` passes simulated noise (white by default, or a user sampler)
through the same operator, giving the empirical distribution of `z` (false-alarm levels) and a
power-density convention `psd_scale` (`N dt / 2`, the white-noise one-sided density). This is a
convention, **not Parseval**: the operator is not unitary; `noise_amp2()` gives the actual floor.
`systematics_curve` gives the posterior-mean systematics `A w_hat` at zero signal, for plotting only.

## Basis builder (minimal)

* `load_spoc_cbvs(path, ...)`: TESS SPOC CBV FITS (SingleScale / MultiScale / Spike) onto a cadence grid.
* `build_basis(flux, mask, k)`: Huber-weighted EM-PCA with missing cadences on an (n_star, n_cad) matrix.
* `screen_variables(...)`: iterative screen (Lomb-Scargle peak S/N, excess scatter against the ensemble
  trend, high-band excess), after removing a few common modes each pass.
* `choose_k(...)`: K by cross-validation over held-out stars, 1-SE rule.

The caller supplies the input matrix. Three options were scoped on real data: (1) raw SAP flux of the
ensemble; (2) the k2sc (v2) time-trend component; (3) the k2sc position-corrected flux. `k2sc_inputs.py`
is a thin optional wrapper that imports k2sc lazily (it needs ~17 GB per star, so it is NOT a
dependency; untested beyond an import guard).

## Scoping result (TESS Sector 20, camera 1, CCD 4)

170 stars of Tmag 8.5-11.5 (138 quiet after screening; 25 held out). Held-out residual scatter
relative to no correction, at 1 h / 1 d / 85 muHz / 1000 muHz (lower is better):

| basis | 1 h | 1 d | 85 muHz | 1000 muHz |
|---|---|---|---|---|
| k2sc time trend (K=8) | 0.29 | 0.19 | 0.72 | 0.92 |
| k2sc position-corrected flux (K=14) | 0.26 | 0.17 | 0.58 | 1.01 |
| raw-SAP ensemble (K=15) | 0.24 | 0.15 | 0.35 | 0.77 |
| SPOC single-scale CBVs (8) | 0.25 | 0.18 | 0.72 | 0.78 |
| SPOC multi-scale + spike (14) | 0.25 | 0.14 | 0.61 | 0.68 |

The k2sc-derived bases did not beat the raw-SAP or SPOC bases there. Caveats: the test stars' own SAP
flux was the target, and k2sc was fed the spacecraft pointing proxy POS_CORR rather than per-star
centroids. Sinusoid leverage was >= 0.97 above 20 muHz for every basis and fell toward 0 below ~1 muHz.

## Not in this first version

No multi-sector stitching, no GP noise model (white `sigma` only), no entropy cleaning or ARD.
Cadences with non-finite data or basis values must be dropped by the caller (`valid_cadences`).
Frequencies equal to a frequency in the basis make `G` singular (leverage 0).

## Development

`uv venv --python 3.12 .venv && uv pip install -e . pytest`, then `pytest -q` (about 4 s, all synthetic).
