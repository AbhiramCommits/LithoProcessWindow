"""Phenomenological resist development.

``develop`` returns the remaining-resist fraction ``R`` in [0, 1]:

    D = 1 / (1 + (I*dose/threshold)^(-n))      # development extent
    R = 1 - D = 1 / (1 + (I*dose/threshold)^n)

with a Gaussian acid-diffusion blur applied to ``I`` first.  The 50% crossing
of ``R`` is exactly the constant-threshold contour ``I*dose = threshold``; the
fast path :func:`threshold_cd` solves that contour by linear interpolation of
``I*dose - threshold`` without evaluating the sigmoid.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import expit

from .config import ResistConfig
from .metrology import CDResult, measure_cd

_TINY = 1e-12


def blur_intensity(
    intensity: np.ndarray,
    sigma_nm: float,
    grid_nm: float = 1.0,
    periodic: bool = False,
) -> np.ndarray:
    """Gaussian acid-diffusion blur (sigma in nm)."""
    arr = np.asarray(intensity, dtype=float)
    if sigma_nm <= 0:
        return arr.copy()
    sigma_px = float(sigma_nm) / float(grid_nm)
    mode = "wrap" if periodic else "nearest"
    return gaussian_filter(arr, sigma=sigma_px, mode=mode, truncate=4.0)


def develop(
    intensity: np.ndarray,
    dose: float,
    resist_cfg: ResistConfig,
    grid_nm: float = 1.0,
    periodic: bool = False,
) -> np.ndarray:
    """Normalised remaining-resist profile in [0, 1]."""
    if dose <= 0:
        raise ValueError("dose must be positive")
    i = blur_intensity(
        intensity, resist_cfg.acid_diffusion_sigma_nm, grid_nm, periodic
    )
    log_ratio = np.log(np.maximum(i * float(dose) / resist_cfg.threshold, _TINY))
    # expit(-n*log_ratio) == 1/(1+ratio**n)
    return expit(-resist_cfg.contrast_n * log_ratio)


def develop_extent(
    intensity: np.ndarray,
    dose: float,
    resist_cfg: ResistConfig,
    grid_nm: float = 1.0,
    periodic: bool = False,
) -> np.ndarray:
    """Development extent D = 1 - R (1 where the resist is fully cleared)."""
    return 1.0 - develop(intensity, dose, resist_cfg, grid_nm, periodic)


def threshold_cd(
    intensity: np.ndarray,
    dose: float,
    resist_cfg: ResistConfig,
    grid_nm: float = 1.0,
    feature_type: str = "line_space",
    *,
    pitch_nm: float | None = None,
    periodic: bool = False,
) -> CDResult:
    """Constant-threshold resist CD (fast path, no sigmoid evaluation).

    The edge is the sub-pixel crossing of ``blurred(I)*dose - threshold``.
    """
    i = blur_intensity(
        intensity, resist_cfg.acid_diffusion_sigma_nm, grid_nm, periodic
    )
    q = i * float(dose) / resist_cfg.threshold - 1.0
    high = _is_line_like(feature_type)
    # For a line the feature is q < 0; for a hole it is q > 0.  Shift both
    # signals so that the edge is the zero level and the feature is positive.
    signal = -q if high else q
    return measure_cd(
        signal,
        grid_nm=grid_nm,
        feature_type=feature_type,
        level=0.0,
        polarity="high",
        pitch_nm=pitch_nm,
        _signal_is_centred=True,
    )


def _is_line_like(feature_type: str) -> bool:
    ft = feature_type.lower()
    return ("line" in ft) or ("island" in ft) or (ft in ("space",))


def resist_model_summary(resist_cfg: ResistConfig) -> dict[str, Any]:
    return {
        "threshold": resist_cfg.threshold,
        "contrast_n": resist_cfg.contrast_n,
        "acid_diffusion_sigma_nm": resist_cfg.acid_diffusion_sigma_nm,
        "model": "Gaussian diffusion + sigmoidal remaining-resist curve",
    }
