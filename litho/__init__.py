"""LithoProcessWindow: scalar computational-lithography process-window tool.

Public entry point
------------------
``simulate(mask, optical_cfg, resist_cfg, dose, defocus_nm) -> dict``

The returned dictionary contains ``cd_nm``, ``nils``, ``contrast``,
``max_intensity`` and ``status`` (plus the intensity and resist profiles for
plotting).
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from .config import (
    LithoConfig,
    OpticalConfig,
    OptimConfig,
    ProcessConfig,
    ResistConfig,
    load_config,
    save_config,
)
from .imaging import abbe_image, aerial_image, coherent_image, incoherent_image, tcc_image
from .masks import Mask, contact_array, isolated_line, line_space, with_bias, with_sraf
from .metrology import CDResult, measure_cd, nilS
from .resist import develop, threshold_cd

__version__ = "0.1.0"

__all__ = [
    "LithoConfig",
    "OpticalConfig",
    "ResistConfig",
    "ProcessConfig",
    "OptimConfig",
    "Mask",
    "line_space",
    "isolated_line",
    "contact_array",
    "with_sraf",
    "with_bias",
    "abbe_image",
    "aerial_image",
    "coherent_image",
    "incoherent_image",
    "tcc_image",
    "develop",
    "threshold_cd",
    "measure_cd",
    "nilS",
    "simulate",
    "load_config",
    "save_config",
]


def simulate(
    mask: Mask | Dict[str, Any] | np.ndarray,
    optical_cfg: OpticalConfig,
    resist_cfg: ResistConfig,
    dose: float = 1.0,
    defocus_nm: float = 0.0,
    *,
    model: str = "develop",
) -> Dict[str, Any]:
    """Run the scalar forward model at one dose/focus point.

    ``model='develop'`` uses the sigmoidal resist + acid diffusion profile and
    the 50% crossing of the remaining resist.  ``model='threshold'`` uses the
    constant-threshold fast path, which has the same 50% contour.
    """
    if isinstance(mask, Mask):
        m = mask
    elif isinstance(mask, dict):
        m = Mask(np.asarray(mask["transmission"]), dict(mask.get("meta", {})))
    else:
        m = Mask(np.asarray(mask), {"feature_type": "line_space"})
    meta = m.meta
    grid = float(meta.get("grid_nm", 1.0))
    feature_type = str(meta.get("feature_type", "line_space"))
    pitch = meta.get("pitch_nm")
    periodic = bool(meta.get("periodic", False))

    intensity = abbe_image(m, optical_cfg, defocus_nm)

    if model == "threshold":
        cd_res = threshold_cd(
            intensity,
            dose,
            resist_cfg,
            grid_nm=grid,
            feature_type=feature_type,
            pitch_nm=pitch,
            periodic=periodic,
        )
        profile = develop(intensity, dose, resist_cfg, grid, periodic)
    elif model == "develop":
        profile = develop(intensity, dose, resist_cfg, grid, periodic)
        cd_res = measure_cd(
            profile,
            grid_nm=grid,
            feature_type=feature_type,
            pitch_nm=pitch,
        )
    else:
        raise ValueError("model must be 'develop' or 'threshold'")

    if np.isfinite(cd_res.cd_nm):
        nils = nilS(intensity, grid, cd_res.cd_nm, feature_type)
    else:
        nils = float("nan")

    from .imaging import image_contrast

    contrast = image_contrast(intensity, meta, profile=profile)
    return {
        "cd_nm": float(cd_res.cd_nm),
        "nils": float(nils),
        "contrast": float(contrast),
        "max_intensity": float(np.max(intensity)),
        "min_intensity": float(np.min(intensity)),
        "status": cd_res.status,
        "detail": cd_res.detail,
        "left_edge_nm": cd_res.left_edge_nm,
        "right_edge_nm": cd_res.right_edge_nm,
        "intensity": intensity,
        "profile": profile,
        "dose": float(dose),
        "defocus_nm": float(defocus_nm),
    }
