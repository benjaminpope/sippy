# API reference

This page lists the main entry points of each module, not every helper. Everything below is
importable from the top level (`import sippy; sippy.periodogram(...)`) except
`sippy.spoc.valid_cadences`, `sippy.basis.ScreenResult` and `sippy.basis.ChooseKResult`, which
are imported from their modules. Importing `sippy` turns on 64-bit floats in JAX.

## Periodogram

::: sippy.periodogram
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members:
        - periodogram
        - Periodogram
        - calibrate_null
        - NullCalibration
        - systematics_curve
        - lambda_from_coefficients

## Ramps and splines

::: sippy.ramps
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members:
        - ramp_basis
        - RampBasis
        - spline_basis
        - SplineBasis
        - combine_bases
        - split_segments
        - DWARF_TAUS
        - GIANT_TAUS

## Building a basis

::: sippy.basis
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members:
        - build_basis
        - Basis
        - fit_coefficients
        - screen_variables
        - ScreenResult
        - choose_k
        - ChooseKResult

## TESS SPOC cotrending basis vectors

::: sippy.spoc
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members:
        - load_spoc_cbvs
        - valid_cadences

## k2sc inputs

::: sippy.k2sc_inputs
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members:
        - build_basis_from_k2sc
        - K2scStar
        - K2scBasis
        - ensemble_matrix
        - run_k2sc

## Smoothing basis vectors

::: sippy.smooth
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members:
        - smooth_basis
