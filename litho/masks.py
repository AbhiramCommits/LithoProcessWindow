"""Mask layout generators for 1D and 2D binary / attenuated-PSM layouts.

A mask is represented by the :class:`Mask` NamedTuple: a (possibly complex)
transmission array plus a metadata dictionary.  Line patterns are returned as
1-D arrays (the optical model is invariant along the line), contact arrays as
2-D arrays.

Binary masks use transmission 1 (clear) / 0 (opaque).  6% attenuated PSM uses
complex transmission ``-0.245`` for the dark features, i.e. 6% intensity and a
180 degree phase shift.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, NamedTuple

import numpy as np

ATT_PSM_TRANSMISSION = -0.245
CLEAR_TRANSMISSION = 1.0

_FEATURE_TYPES = {
    "line_space",
    "isolated_line",
    "contact_array",
}


class Mask(NamedTuple):
    """Transmission array plus metadata (unpacks as ``transmission, meta``)."""

    transmission: np.ndarray
    meta: Dict[str, Any]


def _as_mask(mask: Mask | Dict[str, Any] | np.ndarray) -> Mask:
    if isinstance(mask, Mask):
        return mask
    if isinstance(mask, dict):
        return Mask(np.asarray(mask["transmission"]), dict(mask.get("meta", {})))
    arr = np.asarray(mask)
    return Mask(arr, {"feature_type": "line_space" if arr.ndim == 1 else "contact_array"})


def _dark_transmission(psm: str) -> float:
    psm = psm.lower()
    if psm in ("binary", "bin", "chrome"):
        return 0.0
    if psm in ("att", "att_psm", "psm", "6%", "attenuated"):
        return ATT_PSM_TRANSMISSION
    raise ValueError(f"unknown psm {psm!r}; use 'binary' or 'att'")


def _validate_grid(pitch_nm: float, cd_nm: float, grid_nm: float) -> None:
    if grid_nm <= 0:
        raise ValueError("grid_nm must be positive")
    if pitch_nm <= 0 or cd_nm <= 0:
        raise ValueError("pitch_nm and cd_nm must be positive")
    if cd_nm >= pitch_nm:
        raise ValueError("cd_nm must be smaller than pitch_nm")


def _pixel_axis(n: int, grid_nm: float) -> np.ndarray:
    """Pixel-centre coordinates in nm, with index ``n//2`` at x=0."""
    return (np.arange(n) - n // 2).astype(float) * grid_nm


def _interval_mask(x: np.ndarray, center_nm: float, width_nm: float) -> np.ndarray:
    """Pixels whose centre lies in ``[center-width/2, center+width/2)``."""
    lo = center_nm - 0.5 * width_nm
    hi = center_nm + 0.5 * width_nm
    return (x >= lo) & (x < hi)


def _interval_coverage(
    x: np.ndarray, center_nm: float, width_nm: float, grid_nm: float
) -> np.ndarray:
    """Fractional pixel coverage of a 1-D interval (anti-aliased rasterisation).

    This makes a sub-nm mask-CD bias continuous instead of snapping to the
    nearest whole pixel, which is essential for Monte-Carlo mask-CD noise.
    """
    lo = center_nm - 0.5 * width_nm
    hi = center_nm + 0.5 * width_nm
    left = np.maximum(x - 0.5 * grid_nm, lo)
    right = np.minimum(x + 0.5 * grid_nm, hi)
    return np.clip((right - left) / grid_nm, 0.0, 1.0)


def _finalize_1d(
    transmission: np.ndarray,
    *,
    grid_nm: float,
    cd_nm: float,
    pitch_nm: float | None,
    feature_type: str,
    psm: str,
    n_periods: int | None,
    target_cd_nm: float | None = None,
) -> Mask:
    field_nm = transmission.size * grid_nm
    meta: Dict[str, Any] = {
        "grid_nm": float(grid_nm),
        "cd_nm": float(cd_nm),
        "target_cd_nm": float(target_cd_nm if target_cd_nm is not None else cd_nm),
        "pitch_nm": None if pitch_nm is None else float(pitch_nm),
        "feature_type": feature_type,
        "dimension": 1,
        "psm": psm,
        "n_periods": n_periods,
        "field_nm": float(field_nm),
        "n_samples": int(transmission.size),
        "periodic": n_periods is not None,
        "polarity": "resist_line" if feature_type != "contact_array" else "resist_hole",
    }
    return Mask(transmission, meta)


def line_space(
    pitch_nm: float,
    cd_nm: float,
    grid_nm: float = 1.0,
    n_periods: int = 8,
    *,
    psm: str = "binary",
    target_cd_nm: float | None = None,
) -> Mask:
    """Periodic equal line/space grating.

    The dark lines have width ``cd_nm`` and are centred in each period.  The
    simulated field is exactly ``n_periods * pitch_nm`` wide, so the grating is
    periodic in the FFT window (no spectral leakage).
    """
    _validate_grid(pitch_nm, cd_nm, grid_nm)
    if n_periods < 1:
        raise ValueError("n_periods must be >= 1")
    field_nm = pitch_nm * n_periods
    n = int(round(field_nm / grid_nm))
    if abs(n * grid_nm - field_nm) > 1e-6:
        raise ValueError("grid_nm must divide pitch_nm * n_periods exactly")
    x = _pixel_axis(n, grid_nm)
    cov = np.zeros(n, dtype=float)
    for j in range(n_periods):
        center = -0.5 * field_nm + (j + 0.5) * pitch_nm
        cov = np.maximum(cov, _interval_coverage(x, center, cd_nm, grid_nm))
    dark_t = _dark_transmission(psm)
    t = 1.0 + cov * (dark_t - 1.0)
    if psm == "binary":
        t = np.real(t)
    return _finalize_1d(
        t,
        grid_nm=grid_nm,
        cd_nm=cd_nm,
        pitch_nm=pitch_nm,
        feature_type="line_space",
        psm=psm,
        n_periods=n_periods,
        target_cd_nm=target_cd_nm,
    )


def isolated_line(
    cd_nm: float,
    field_nm: float = 1280.0,
    grid_nm: float = 1.0,
    *,
    psm: str = "binary",
    target_cd_nm: float | None = None,
) -> Mask:
    """A single dark line centred in a clear field."""
    _validate_grid(field_nm, cd_nm, grid_nm)
    n = int(round(field_nm / grid_nm))
    if abs(n * grid_nm - field_nm) > 1e-6:
        raise ValueError("grid_nm must divide field_nm exactly")
    x = _pixel_axis(n, grid_nm)
    cov = _interval_coverage(x, 0.0, cd_nm, grid_nm)
    dark_t = _dark_transmission(psm)
    t = 1.0 + cov * (dark_t - 1.0)
    if psm == "binary":
        t = np.real(t)
    return _finalize_1d(
        t,
        grid_nm=grid_nm,
        cd_nm=cd_nm,
        pitch_nm=None,
        feature_type="isolated_line",
        psm=psm,
        n_periods=None,
        target_cd_nm=target_cd_nm,
    )


def contact_array(
    cd_nm: float,
    pitch_nm: float | None = None,
    grid_nm: float = 1.0,
    n_periods: int = 5,
    *,
    psm: str = "binary",
    tone: str = "dark_field",
    target_cd_nm: float | None = None,
) -> Mask:
    """Square contact array.

    ``tone='dark_field'`` (default) puts clear square openings of side
    ``cd_nm`` on an opaque (or attenuated) background, the usual contact-hole
    layout.  ``tone='clear_field'`` puts opaque squares on a clear background.
    """
    if pitch_nm is None:
        pitch_nm = 2.0 * cd_nm
    _validate_grid(pitch_nm, cd_nm, grid_nm)
    if tone not in ("dark_field", "clear_field"):
        raise ValueError("tone must be 'dark_field' or 'clear_field'")
    if n_periods < 1:
        raise ValueError("n_periods must be >= 1")
    field_nm = pitch_nm * n_periods
    n = int(round(field_nm / grid_nm))
    if abs(n * grid_nm - field_nm) > 1e-6:
        raise ValueError("grid_nm must divide pitch_nm * n_periods exactly")
    x = _pixel_axis(n, grid_nm)
    y = _pixel_axis(n, grid_nm)
    cov = np.zeros((n, n), dtype=float)
    for j in range(n_periods):
        cx = -0.5 * field_nm + (j + 0.5) * pitch_nm
        covx = _interval_coverage(x, cx, cd_nm, grid_nm)
        for i in range(n_periods):
            cy = -0.5 * field_nm + (i + 0.5) * pitch_nm
            covy = _interval_coverage(y, cy, cd_nm, grid_nm)
            cov = np.maximum(cov, np.outer(covy, covx))
    dark_t = _dark_transmission(psm)
    if tone == "dark_field":
        t = dark_t + cov * (CLEAR_TRANSMISSION - dark_t)
    else:
        t = 1.0 + cov * (dark_t - 1.0)
    if psm == "binary":
        t = np.real(t)
    meta: Dict[str, Any] = {
        "grid_nm": float(grid_nm),
        "cd_nm": float(cd_nm),
        "target_cd_nm": float(target_cd_nm if target_cd_nm is not None else cd_nm),
        "pitch_nm": float(pitch_nm),
        "feature_type": "contact_array",
        "dimension": 2,
        "psm": psm,
        "tone": tone,
        "n_periods": n_periods,
        "field_nm": float(field_nm),
        "n_samples": int(n * n),
        "periodic": True,
        "polarity": "resist_hole" if tone == "dark_field" else "resist_island",
    }
    return Mask(t, meta)


def with_sraf(
    mask: Mask | Dict[str, Any] | np.ndarray,
    sraf_width_nm: float,
    sraf_offset_nm: float,
    *,
    sraf_transmission: float | None = None,
    max_bars: int = 64,
) -> Mask:
    """Add sub-resolution assist features beside every main dark feature.

    ``sraf_offset_nm`` is the clear gap between the main-feature edge and the
    nearest SRAF edge.  Each main feature receives one bar on each side when
    the bar fits entirely in clear field and does not touch another dark
    feature or SRAF.  ``sraf_transmission`` defaults to the main dark
    transmission (0 for binary, -0.245 for 6% att-PSM).

    Only 1-D line layouts are supported; for a 2-D mask the input is returned
    unchanged with ``meta['sraf']['applied'] = False``.
    """
    m = _as_mask(mask)
    meta = dict(m.meta)
    sraf_meta: Dict[str, Any] = {
        "applied": False,
        "width_nm": float(sraf_width_nm),
        "offset_nm": float(sraf_offset_nm),
        "centers_nm": [],
    }
    if sraf_width_nm <= 0:
        meta["sraf"] = sraf_meta
        return Mask(m.transmission.copy(), meta)
    if m.transmission.ndim != 1:
        meta["sraf"] = sraf_meta
        return Mask(m.transmission.copy(), meta)

    t = np.array(m.transmission, copy=True)
    grid = float(meta["grid_nm"])
    x = _pixel_axis(t.size, grid)
    dark_t = _dark_transmission(meta.get("psm", "binary"))
    if sraf_transmission is None:
        sraf_transmission = dark_t
    if np.iscomplexobj(t):
        sraf_t = complex(sraf_transmission)
    else:
        sraf_t = float(np.real(sraf_transmission))

    # Feature mask at the 50% transmission contour.
    dark = np.abs(t - 1.0) > 0.5 * np.abs(dark_t - 1.0)
    # Contiguous dark runs.
    padded = np.concatenate(([False], dark, [False]))
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    runs = list(zip(edges[0::2], edges[1::2] - 1))
    candidates: list[tuple[float, float]] = []
    for lo, hi in runs:
        left_edge = x[lo] - 0.5 * grid
        right_edge = x[hi] + 0.5 * grid
        candidates.append((left_edge - sraf_offset_nm - sraf_width_nm,
                           left_edge - sraf_offset_nm))
        candidates.append((right_edge + sraf_offset_nm,
                           right_edge + sraf_offset_nm + sraf_width_nm))

    added = 0
    centers: list[float] = []
    occupied = np.zeros(t.size, dtype=bool)
    for a, b in candidates:
        if added >= max_bars:
            break
        if a < x[0] - 0.5 * grid or b > x[-1] + 0.5 * grid:
            continue
        sel = (x >= a) & (x < b)
        if not np.any(sel):
            continue
        if np.any(dark & sel) or np.any(occupied & sel):
            continue
        occupied |= sel
        cov = _interval_coverage(x, 0.5 * (a + b), b - a, grid)
        t = t * (1.0 - cov) + sraf_t * cov
        centers.append(0.5 * (a + b))
        added += 1

    sraf_meta.update({"applied": added > 0, "n_bars": added, "centers_nm": centers})
    meta["sraf"] = sraf_meta
    meta["cd_nm"] = float(meta.get("cd_nm", 0.0))
    return Mask(t, meta)


def with_bias(
    mask: Mask | Dict[str, Any] | np.ndarray,
    bias_nm: float,
) -> Mask:
    """Rebuild a parametric mask with its main-feature CD changed by ``bias_nm``.

    Rebuilding from the stored layout parameters is exact and avoids
    pixel-level distance-transform artefacts.  For masks without a recognised
    builder recipe a signed-distance bias is used.
    """
    m = _as_mask(mask)
    meta = dict(m.meta)
    if abs(bias_nm) < 1e-12:
        return Mask(m.transmission.copy(), meta)
    ft = meta.get("feature_type")
    cd = float(meta.get("cd_nm", 0.0))
    target = meta.get("target_cd_nm")
    if cd + bias_nm <= 0:
        raise ValueError("bias would make CD non-positive")
    psm = meta.get("psm", "binary")
    if ft == "line_space" and meta.get("pitch_nm"):
        out = line_space(
            float(meta["pitch_nm"]), cd + bias_nm, float(meta["grid_nm"]),
            int(meta["n_periods"]), psm=psm, target_cd_nm=target,
        )
    elif ft == "isolated_line":
        out = isolated_line(
            cd + bias_nm, float(meta["field_nm"]), float(meta["grid_nm"]),
            psm=psm, target_cd_nm=target,
        )
    elif ft == "contact_array" and meta.get("pitch_nm"):
        out = contact_array(
            cd + bias_nm, float(meta["pitch_nm"]), float(meta["grid_nm"]),
            int(meta["n_periods"]), psm=psm, tone=meta.get("tone", "dark_field"),
            target_cd_nm=target,
        )
    else:
        return _distance_bias(m, bias_nm)
    new_meta = dict(out.meta)
    new_meta["bias_nm"] = float(meta.get("bias_nm", 0.0)) + float(bias_nm)
    if meta.get("sraf", {}).get("applied") and out.transmission.ndim == 1:
        # Re-apply assist features using the same width/offset so that a biased
        # mask keeps its SRAFs (needed for MEEF and yield verification).
        out2 = with_sraf(
            out,
            float(meta["sraf"]["width_nm"]),
            float(meta["sraf"]["offset_nm"]),
        )
        new_meta = dict(out2.meta)
        new_meta["bias_nm"] = float(meta.get("bias_nm", 0.0)) + float(bias_nm)
        out = out2
    if "sraf" in meta and "sraf" not in new_meta:
        new_meta["sraf"] = meta["sraf"]
    if abs(bias_nm) > 1e-12:
        new_meta["rebuilt_with_bias"] = True
    return Mask(out.transmission, new_meta)


def _distance_bias(m: Mask, bias_nm: float) -> Mask:
    """Fallback CD bias using a signed Euclidean distance transform."""
    from scipy import ndimage

    t = m.transmission
    meta = dict(m.meta)
    grid = float(meta.get("grid_nm", 1.0))
    dark = np.abs(t - 1.0) > 1e-9
    if not np.any(dark):
        return Mask(t.copy(), meta)
    d_in = ndimage.distance_transform_edt(dark) * grid
    d_out = ndimage.distance_transform_edt(~dark) * grid
    signed = d_in - d_out
    new_dark = signed > -0.5 * bias_nm
    dark_t = t[dark][0]
    out = np.ones_like(t)
    out[new_dark] = dark_t
    meta["bias_nm"] = float(meta.get("bias_nm", 0.0)) + float(bias_nm)
    return Mask(out, meta)
