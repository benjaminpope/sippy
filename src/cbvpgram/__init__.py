"""cbvpgram: periodogram marginalised over a common-mode systematics basis (first version)."""
import jax

jax.config.update("jax_enable_x64", True)

from .periodogram import (  # noqa: E402
    NullCalibration,
    Periodogram,
    calibrate_null,
    lambda_from_coefficients,
    periodogram,
    systematics_curve,
)
from .basis import Basis, build_basis, choose_k, fit_coefficients, screen_variables  # noqa: E402
from .spoc import load_spoc_cbvs  # noqa: E402

__all__ = [
    "Basis", "NullCalibration", "Periodogram", "build_basis", "calibrate_null", "choose_k",
    "fit_coefficients", "lambda_from_coefficients", "load_spoc_cbvs", "periodogram",
    "screen_variables", "systematics_curve",
]
