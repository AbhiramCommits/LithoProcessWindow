"""CD metrology from developed resist profiles.

Edges are located by linear interpolation at the 50% crossing, giving
sub-pixel CD values.  Failures return ``NaN`` and a reason code in
``CDResult.status`` instead of raising.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from scipy import ndimage

_TINY = 1e-12


class CDResult(NamedTuple):
    cd_nm: float
    status: str
    left_edge_nm: float | None = None
    right_edge_nm: float | None = None
    detail: str | None = None


def _is_line_like(feature_type: str) -> bool:
    ft = feature_type.lower()
    return ("line" in ft) or ("island" in ft)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.concatenate(([False], np.asarray(mask, dtype=bool), [False]))
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    return [(int(a), int(b) - 1) for a, b in zip(edges[0::2], edges[1::2])]


def _edge_crossing(
    values: np.ndarray,
    level: float,
    index_in: int,
    index_out: int,
    grid_nm: float,
) -> float:
    """Sub-pixel crossing between an in-feature and out-of-feature index."""
    n = values.size
    v_in = float(values[index_in % n])
    v_out = float(values[index_out % n])
    frac = (level - v_out) / (v_in - v_out) if v_in != v_out else 0.5
    frac = float(np.clip(frac, 0.0, 1.0))
    if index_in == 0 and index_out == n - 1:  # wrapped left edge
        x0 = -0.5 * (n - 1) * grid_nm
        return x0 - grid_nm * (1.0 - frac)
    if index_in == n - 1 and index_out == 0:  # wrapped right edge
        return (index_in + frac) * grid_nm - 0.5 * (n - 1) * grid_nm
    return (index_out + frac * (index_in - index_out)) * grid_nm - 0.5 * (
        n - 1
    ) * grid_nm


def _measure_1d(
    values: np.ndarray,
    grid_nm: float,
    level: float,
    high: bool,
    feature_type: str,
    pitch_nm: float | None,
) -> CDResult:
    v = np.asarray(values, dtype=float)
    n = v.size
    s = v if high else -v
    lvl = level if high else -level
    mask = s >= lvl
    if not np.any(mask):
        return CDResult(float("nan"), "no_print", detail="feature level not reached")
    if np.all(mask):
        return CDResult(float("nan"), "bridge", detail="entire field is feature")
    runs = _runs(mask)
    mid = n // 2
    # Choose the run whose centre is closest to the field centre.
    best = min(runs, key=lambda r: abs(0.5 * (r[0] + r[1]) - mid))
    lo, hi = best
    width_idx = hi - lo + 1
    field_nm = n * grid_nm
    if pitch_nm and width_idx * grid_nm > 1.25 * pitch_nm:
        return CDResult(
            float("nan"), "bridge", detail="feature wider than 1.25 pitch"
        )
    if not pitch_nm and width_idx * grid_nm > 0.6 * field_nm:
        return CDResult(float("nan"), "bridge", detail="feature spans most of field")

    left = _edge_crossing(s, lvl, lo, (lo - 1) % n, grid_nm)
    right = _edge_crossing(s, lvl, hi, (hi + 1) % n, grid_nm)
    if left > right:
        left, right = right, left
    cd = right - left
    if not np.isfinite(cd) or cd <= 0:
        return CDResult(float("nan"), "measurement_error", detail="non-positive CD")
    if width_idx * grid_nm >= 0.95 * field_nm:
        return CDResult(float("nan"), "bridge", detail="feature wraps field")
    return CDResult(float(cd), "ok", float(left), float(right))


def _measure_2d(
    profile: np.ndarray,
    grid_nm: float,
    level: float,
    high: bool,
    feature_type: str,
    pitch_nm: float | None,
) -> CDResult:
    p = np.asarray(profile, dtype=float)
    s = p if high else -p
    lvl = level if high else -level
    mask = s >= lvl
    if not np.any(mask):
        return CDResult(float("nan"), "no_print", detail="no feature region")
    if np.all(mask):
        return CDResult(float("nan"), "bridge", detail="entire field is feature")
    labels, nlab = ndimage.label(mask)
    ny, nx = p.shape
    cy, cx = ny // 2, nx // 2
    if not mask[cy, cx]:
        # nearest feature pixel to the field centre
        yy, xx = np.nonzero(mask)
        k = int(np.argmin((yy - cy) ** 2 + (xx - cx) ** 2))
        cy, cx = int(yy[k]), int(xx[k])
    lab = labels[cy, cx]
    comp = labels == lab
    yy, xx = np.nonzero(comp)
    y0, y1, x0, x1 = yy.min(), yy.max(), xx.min(), xx.max()
    if (
        x0 == 0
        or y0 == 0
        or x1 == nx - 1
        or y1 == ny - 1
    ):
        return CDResult(float("nan"), "bridge", detail="feature touches field edge")
    if pitch_nm and max(x1 - x0 + 1, y1 - y0 + 1) * grid_nm > 1.25 * pitch_nm:
        return CDResult(float("nan"), "bridge", detail="feature wider than 1.25 pitch")

    # Cut through the component centroid (fall back to bbox centre for a
    # horseshoe-shaped component).
    r = int(round(np.mean(yy)))
    c = int(round(np.mean(xx)))
    row = p[r, :]
    col = p[:, c]
    wx = _measure_1d(row, grid_nm, level, high, feature_type, pitch_nm)
    wy = _measure_1d(col, grid_nm, level, high, feature_type, pitch_nm)
    if not (np.isfinite(wx.cd_nm) and np.isfinite(wy.cd_nm)):
        bad = wx if not np.isfinite(wx.cd_nm) else wy
        return CDResult(float("nan"), bad.status, detail=bad.detail)
    cd = 0.5 * (wx.cd_nm + wy.cd_nm)
    return CDResult(float(cd), "ok", None, None, detail=f"wx={wx.cd_nm:.3f};wy={wy.cd_nm:.3f}")


def measure_cd(
    profile: np.ndarray,
    grid_nm: float = 1.0,
    feature_type: str = "line_space",
    *,
    level: float = 0.5,
    polarity: str | None = None,
    pitch_nm: float | None = None,
    _signal_is_centred: bool = False,
) -> CDResult:
    """Measure the CD of the central feature.

    Parameters
    ----------
    profile : array
        Developed resist fraction (1-D, or 2-D for contacts) *or*, with
        ``_signal_is_centred=True``, a signal whose zero level is the resist
        edge (used by the constant-threshold fast path).
    feature_type : str
        ``line_space`` / ``isolated_line`` (resist-present line) or
        ``contact_array`` / ``hole`` (cleared hole).
    polarity : {"high", "low", None}
        Whether the feature is the high or low side of ``level``.  Defaults
        from ``feature_type``.
    """
    arr = np.asarray(profile, dtype=float)
    if arr.ndim == 3:
        arr = arr[arr.shape[0] // 2]
    if polarity is None:
        high = _is_line_like(feature_type) if not _signal_is_centred else True
    else:
        high = polarity.lower() == "high"
    if arr.ndim == 1:
        return _measure_1d(arr, grid_nm, level, high, feature_type, pitch_nm)
    if arr.ndim == 2:
        # For a line pattern stored as a 2-D image, use the central row.
        if _is_line_like(feature_type) and "contact" not in feature_type.lower():
            return _measure_1d(
                arr[arr.shape[0] // 2, :],
                grid_nm,
                level,
                high,
                feature_type,
                pitch_nm,
            )
        return _measure_2d(arr, grid_nm, level, high, feature_type, pitch_nm)
    raise ValueError("profile must be 1-D or 2-D")


def measure_cd_uniformity(
    profile_or_cds: np.ndarray,
    grid_nm: float = 1.0,
    feature_type: str = "line_space",
) -> dict[str, Any]:
    """CD mean/sigma/range across a field or across a 2-D line profile."""
    arr = np.asarray(profile_or_cds, dtype=float)
    if arr.ndim == 2:
        cds = []
        for row in arr:
            r = measure_cd(row, grid_nm, feature_type)
            if np.isfinite(r.cd_nm):
                cds.append(r.cd_nm)
        cds = np.asarray(cds)
    elif arr.ndim == 1 and arr.size > 4 and np.nanmax(arr) <= 0.5000001:
        # Looks like a 1-D resist profile at a single y: no across-field data.
        return {
            "mean_nm": float("nan"),
            "sigma_nm": float("nan"),
            "range_nm": float("nan"),
            "three_sigma_nm": float("nan"),
            "uniformity_pct": float("nan"),
            "status": "requires_2d_profile",
            "n": 0,
        }
    else:
        cds = arr[np.isfinite(arr)]
    if cds.size == 0:
        return {
            "mean_nm": float("nan"),
            "sigma_nm": float("nan"),
            "range_nm": float("nan"),
            "three_sigma_nm": float("nan"),
            "uniformity_pct": float("nan"),
            "status": "no_valid_cd",
            "n": 0,
        }
    mean = float(np.mean(cds))
    sigma = float(np.std(cds, ddof=1)) if cds.size > 1 else 0.0
    return {
        "mean_nm": mean,
        "sigma_nm": sigma,
        "range_nm": float(np.max(cds) - np.min(cds)),
        "three_sigma_nm": 3.0 * sigma,
        "uniformity_pct": 100.0 * 3.0 * sigma / mean if mean else float("nan"),
        "status": "ok",
        "n": int(cds.size),
    }


def line_edge_roughness_proxy(
    profile: np.ndarray, grid_nm: float, feature_type: str = "line_space"
) -> dict[str, Any]:
    """3-sigma left/right edge placement and line-width roughness proxies.

    Requires a 2-D profile whose rows sample independent line-edge positions.
    Our forward model is deterministic and y-invariant, so this is only a
    measurement utility; it returns ``status='requires_2d_profile'`` for 1-D
    input.
    """
    p = np.asarray(profile, dtype=float)
    if p.ndim != 2:
        return {"status": "requires_2d_profile", "ler_3sigma_nm": float("nan"),
                "lwr_3sigma_nm": float("nan"), "n": 0}
    lefts, rights, widths = [], [], []
    for row in p:
        r = measure_cd(row, grid_nm, feature_type)
        if np.isfinite(r.cd_nm) and r.left_edge_nm is not None:
            lefts.append(r.left_edge_nm)
            rights.append(r.right_edge_nm)
            widths.append(r.cd_nm)
    if len(widths) < 2:
        return {"status": "no_valid_edges", "ler_3sigma_nm": float("nan"),
                "lwr_3sigma_nm": float("nan"), "n": len(widths)}
    ler = np.std(np.r_[lefts, rights], ddof=1)
    lwr = np.std(widths, ddof=1)
    return {
        "status": "ok",
        "ler_3sigma_nm": float(3.0 * ler),
        "lwr_3sigma_nm": float(3.0 * lwr),
        "n": len(widths),
    }


def sidewall_angle(
    profile: np.ndarray,
    grid_nm: float,
    resist_thickness_nm: float = 50.0,
    feature_type: str = "line_space",
) -> dict[str, Any]:
    """Sidewall-angle proxy from the 10-90% horizontal edge transition.

    Because the model has no vertical resist dimension, the angle is
    ``atan(resist_thickness / transition_width)``; it is a relative indicator,
    not an absolute sidewall angle.
    """
    arr = np.asarray(profile, dtype=float)
    if arr.ndim == 2:
        arr = arr[arr.shape[0] // 2, :]
    high = _is_line_like(feature_type)
    s = arr if high else -arr
    mask = s >= (0.5 if high else -0.5)
    runs = _runs(mask)
    if not runs:
        return {"status": "no_print", "angle_deg": float("nan")}
    mid = s.size // 2
    lo, hi = min(runs, key=lambda r: abs(0.5 * (r[0] + r[1]) - mid))
    # Right edge transition 0.9 -> 0.1 of the resist signal.
    n = s.size
    idx = np.arange(max(0, hi - 4), min(n, hi + 6))
    vals = s[idx]
    try:
        x90 = np.interp(0.9 * np.max(s), vals, idx)
        x10 = np.interp(0.1 * np.max(s), vals[::-1], idx[::-1])
    except Exception:
        return {"status": "measurement_error", "angle_deg": float("nan")}
    width = abs(x90 - x10) * grid_nm
    if width <= 1e-9:
        return {"status": "ok", "angle_deg": 90.0, "transition_nm": 0.0}
    angle = np.degrees(np.arctan2(resist_thickness_nm, width))
    return {
        "status": "ok",
        "angle_deg": float(angle),
        "transition_nm": float(width),
        "proxy": True,
    }


def nilS(
    intensity: np.ndarray,
    grid_nm: float = 1.0,
    cd_nm: float = 45.0,
    feature_type: str = "line_space",
) -> float:
    """Normalised image log-slope at the measured feature edges.

    ``NILS = CD * |d ln I / dx|`` at each edge, averaged over the two (or four)
    edges.  The line centre is the intensity minimum for a resist line and the
    maximum for a contact hole.
    """
    arr = np.asarray(intensity, dtype=float)
    high = not _is_line_like(feature_type)
    if arr.ndim == 2 and "contact" not in feature_type.lower():
        arr = arr[arr.shape[0] // 2, :]
    if arr.ndim == 1:
        n = arr.size
        c = int(np.argmax(arr) if high else np.argmin(arr))
        half = 0.5 * cd_nm / grid_nm
        xg = (np.arange(n) - 0.5 * (n - 1)) * grid_nm
        logi = np.log(np.maximum(arr, _TINY))
        grad = np.gradient(logi, grid_nm)
        xc = (c - 0.5 * (n - 1)) * grid_nm
        edges = [xc - cd_nm / 2.0, xc + cd_nm / 2.0]
        slopes = np.interp(edges, xg, np.abs(grad))
        if not np.all(np.isfinite(slopes)):
            return float("nan")
        return float(cd_nm * np.mean(slopes))

    # 2-D contact: two orthogonal cuts through the intensity maximum.
    cy, cx = np.unravel_index(int(np.argmax(arr)), arr.shape)
    vals = []
    for cut, g in ((arr[cy, :], 1.0), (arr[:, cx], 1.0)):
        n = cut.size
        c = int(np.argmax(cut))
        logi = np.log(np.maximum(cut, _TINY))
        grad = np.gradient(logi, grid_nm)
        xg = (np.arange(n) - 0.5 * (n - 1)) * grid_nm
        xc = (c - 0.5 * (n - 1)) * grid_nm
        for e in (xc - cd_nm / 2.0, xc + cd_nm / 2.0):
            vals.append(float(cd_nm * abs(np.interp(e, xg, grad))))
    return float(np.mean(vals)) if vals else float("nan")
