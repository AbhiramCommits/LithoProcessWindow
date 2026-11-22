"""Resist-threshold calibration shared by the script and the tests."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
from scipy.optimize import brentq

from .config import OpticalConfig, ResistConfig
from .imaging import abbe_image
from .masks import Mask, _as_mask
from .metrology import measure_cd
from .resist import develop, threshold_cd


def _cd_develop(
    intensity: np.ndarray,
    dose: float,
    resist_cfg: ResistConfig,
    mask: Mask,
) -> float:
    grid = float(mask.meta.get("grid_nm", 1.0))
    periodic = bool(mask.meta.get("periodic", False))
    profile = develop(intensity, dose, resist_cfg, grid, periodic)
    res = measure_cd(
        profile,
        grid_nm=grid,
        feature_type=str(mask.meta.get("feature_type", "line_space")),
        pitch_nm=mask.meta.get("pitch_nm"),
    )
    return res.cd_nm


def calibrate_threshold(
    mask: Mask | dict,
    optical_cfg: OpticalConfig,
    resist_cfg: ResistConfig,
    target_cd_nm: float,
    *,
    dose: float = 1.0,
    focus_nm: float = 0.0,
    n_scan: int = 260,
    tol_nm: float = 1e-6,
) -> dict[str, Any]:
    """Solve for the resist threshold giving ``target_cd_nm`` at nominal.

    A finite scan locates a sign-changing bracket (the constant-threshold CD is
    monotonic in threshold on its physical branch) and ``scipy.optimize.brentq``
    refines it.  The CD is measured from the full developed profile, so the
    calibration round-trips through the forward simulator.
    """
    m = _as_mask(mask)
    intensity = abbe_image(m, optical_cfg, focus_nm)
    i_max = float(np.max(intensity))
    i_min = float(np.min(intensity))
    t_lo = max(1e-4, 0.02 * i_min)
    t_hi = max(0.95, 1.15 * i_max)
    ts = np.linspace(t_lo, t_hi, n_scan)
    cds = np.array(
        [_cd_develop(intensity, dose, replace(resist_cfg, threshold=float(t)), m)
         for t in ts],
        dtype=float,
    )
    brackets = []
    for k in range(ts.size - 1):
        f0 = cds[k] - target_cd_nm
        f1 = cds[k + 1] - target_cd_nm
        if np.isfinite(f0) and np.isfinite(f1) and f0 * f1 < 0:
            brackets.append((float(ts[k]), float(ts[k + 1]), abs(f0) + abs(f1)))
    if not brackets:
        finite = cds[np.isfinite(cds)]
        raise RuntimeError(
            f"could not bracket target CD {target_cd_nm} nm; finite CD range "
            f"{finite.min() if finite.size else 'none'}..{finite.max() if finite.size else 'none'}"
        )
    # Prefer the bracket whose endpoints are closest to the target.
    brackets.sort(key=lambda b: b[2])
    lo, hi, _ = brackets[0]

    def f(t: float) -> float:
        return _cd_develop(
            intensity, dose, replace(resist_cfg, threshold=float(t)), m
        ) - target_cd_nm

    threshold = float(brentq(f, lo, hi, xtol=tol_nm, rtol=1e-12, maxiter=200))
    rc = replace(resist_cfg, threshold=threshold)
    cd_dev = _cd_develop(intensity, dose, rc, m)
    fast = threshold_cd(
        intensity,
        dose,
        rc,
        grid_nm=float(m.meta.get("grid_nm", 1.0)),
        feature_type=str(m.meta.get("feature_type", "line_space")),
        pitch_nm=m.meta.get("pitch_nm"),
        periodic=bool(m.meta.get("periodic", False)),
    )
    return {
        "threshold": threshold,
        "target_cd_nm": float(target_cd_nm),
        "cd_develop_nm": float(cd_dev),
        "cd_threshold_fast_nm": float(fast.cd_nm),
        "roundtrip_error_nm": float(cd_dev - target_cd_nm),
        "fast_path_error_nm": float(fast.cd_nm - cd_dev),
        "bracket": [lo, hi],
        "dose": float(dose),
        "focus_nm": float(focus_nm),
        "scan_points": int(n_scan),
        "n_brackets": len(brackets),
        "intensity_min": i_min,
        "intensity_max": i_max,
    }
