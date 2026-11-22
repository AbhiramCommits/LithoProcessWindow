"""Scalar partially-coherent imaging.

Abbe summation
--------------
For each source point ``s`` (normalised pupil coordinate ``f_s = sigma_s NA/lambda``)
the partially-coherent intensity is

    I(x) = sum_s w_s | IFFT[ T(f) P(f + f_s) ](x) |^2 ,

where ``T = FFT[t]`` is the mask spectrum and ``P`` is the circular pupil with
the *exact* defocus phase

    P(f) = circ(|f| <= NA/lambda) exp[ +i (2 pi/lambda) z (n - sqrt(n^2 - (lambda f)^2)) ].

This is the sign convention requested in the brief.  The Fresnel-quadratic
approximation ``exp(+i pi lambda z f^2 / n)`` is available through
``OpticalConfig.defocus_model='fresnel'``.  Both are evaluated on the FFT
frequency grid; no interpolation of the mask spectrum is required.

The Hopkins/TCC path forms

    TCC(f1,f2) = sum_s w_s P(f1+f_s) P*(f2+f_s)

on the (truncated) set of mask-spectrum frequencies that can reach the pupil,
diagonalises it, and reconstructs the image as

    I(x) = sum_k lambda_k | IFFT[ T(f) v_k(f) ](x) |^2 .

With all kernels this is algebraically identical to the Abbe sum.
"""

from __future__ import annotations

from typing import Any, Dict, NamedTuple, Tuple

import numpy as np

from .config import OpticalConfig
from .masks import Mask, _as_mask


class Source(NamedTuple):
    points: np.ndarray  # (S, 2) normalised pupil coordinates
    weights: np.ndarray  # (S,) sum to 1


def annular_source(
    cfg: OpticalConfig, n_radial: int | None = None, n_angular: int | None = None
) -> Source:
    """Equal-area polar discretisation of an annular (or disk) source."""
    n_radial = cfg.n_source_radial if n_radial is None else int(n_radial)
    n_angular = cfg.n_source_angular if n_angular is None else int(n_angular)
    if n_radial < 1 or n_angular < 3:
        raise ValueError("need n_radial >= 1 and n_angular >= 3")
    s_in, s_out = cfg.sigma_inner, cfg.sigma_outer
    if s_out <= 0:
        return Source(np.zeros((1, 2)), np.ones(1))
    r2_in, r2_out = s_in**2, s_out**2
    points = []
    # Equal-area rings: midpoint in r^2.
    for k in range(n_radial):
        r2 = r2_in + (k + 0.5) * (r2_out - r2_in) / n_radial
        r = np.sqrt(r2)
        offset = 0.5 * np.pi / n_angular * (k % 2)
        for j in range(n_angular):
            theta = 2.0 * np.pi * j / n_angular + offset
            points.append((r * np.cos(theta), r * np.sin(theta)))
    points = np.asarray(points, dtype=float)
    weights = np.full(points.shape[0], 1.0 / points.shape[0])
    return Source(points, weights)


def coherent_source() -> Source:
    return Source(np.zeros((1, 2)), np.ones(1))


def incoherent_source() -> Source:
    return annular_source(
        OpticalConfig(sigma_inner=0.0, sigma_outer=1.0, n_source_radial=6,
                      n_source_angular=24)
    )


def _pupil_array(
    fx: np.ndarray,
    fy: np.ndarray,
    cfg: OpticalConfig,
    defocus_nm: float,
    sx: float = 0.0,
    sy: float = 0.0,
) -> np.ndarray:
    """Pupil evaluated at ``f + f_s`` (``f_s = sigma_s * NA/lambda``)."""
    kmax = cfg.k_max
    shift_x = sx * kmax
    shift_y = sy * kmax
    r2 = (fx + shift_x) ** 2 + (fy + shift_y) ** 2
    inside = r2 <= kmax**2
    if abs(defocus_nm) < 1e-15:
        return inside.astype(np.complex128)
    n = cfg.immersion_index
    lam = cfg.wavelength_nm
    # lambda^2 r^2 <= NA^2 < n^2 inside the pupil, so the sqrt is real.
    arg = np.clip(n * n - (lam * lam) * r2[inside], 1e-12, None)
    if cfg.defocus_model == "exact":
        phase = (2.0 * np.pi / lam) * defocus_nm * (n - np.sqrt(arg))
    else:  # Fresnel quadratic expansion
        phase = np.pi * lam * defocus_nm * r2[inside] / n
    out = np.zeros_like(r2, dtype=np.complex128)
    out[inside] = np.exp(1j * phase)
    return out


def _fft_frequencies_1d(n: int, grid_nm: float) -> np.ndarray:
    return np.fft.fftfreq(n, d=grid_nm)


def _fft_frequencies_2d(
    shape: Tuple[int, int], grid_nm: float
) -> Tuple[np.ndarray, np.ndarray]:
    ny, nx = shape
    fx = _fft_frequencies_1d(nx, grid_nm)
    fy = _fft_frequencies_1d(ny, grid_nm)
    return np.meshgrid(fx, fy)


def abbe_image(
    mask: Mask | Dict[str, Any] | np.ndarray,
    cfg: OpticalConfig,
    defocus_nm: float = 0.0,
    *,
    source: Source | None = None,
) -> np.ndarray:
    """Partially-coherent aerial image intensity (Abbe summation)."""
    m = _as_mask(mask)
    t = np.asarray(m.transmission)
    src = annular_source(cfg) if source is None else source
    if t.ndim not in (1, 2):
        raise ValueError("mask must be 1-D or 2-D")
    grid = float(m.meta.get("grid_nm", 1.0))
    if t.ndim == 1:
        n = t.size
        f = _fft_frequencies_1d(n, grid)
        T = np.fft.fft(t)
        intensity = np.zeros(n, dtype=float)
        for (sx, sy), w in zip(src.points, src.weights):
            P = _pupil_array(f, 0.0, cfg, defocus_nm, sx, sy)
            E = np.fft.ifft(T * P)
            intensity += w * np.abs(E) ** 2
        return intensity

    ny, nx = t.shape
    if nx != ny:
        # FFTs support rectangular fields, but the source/pupil grids do too.
        pass
    fx, fy = _fft_frequencies_2d(t.shape, grid)
    T = np.fft.fft2(t)
    intensity = np.zeros(t.shape, dtype=float)
    for (sx, sy), w in zip(src.points, src.weights):
        P = _pupil_array(fx, fy, cfg, defocus_nm, sx, sy)
        E = np.fft.ifft2(T * P)
        intensity += w * np.abs(E) ** 2
    return intensity


def aerial_image(
    mask: Mask | Dict[str, Any] | np.ndarray,
    optical_cfg: OpticalConfig,
    defocus_nm: float = 0.0,
) -> np.ndarray:
    """Alias for :func:`abbe_image` (the forward imaging entry point)."""
    return abbe_image(mask, optical_cfg, defocus_nm)


def coherent_image(
    mask: Mask | Dict[str, Any] | np.ndarray,
    cfg: OpticalConfig,
    defocus_nm: float = 0.0,
) -> np.ndarray:
    """Coherent limit: a single on-axis source point."""
    return abbe_image(mask, cfg, defocus_nm, source=coherent_source())


def incoherent_image(
    mask: Mask | Dict[str, Any] | np.ndarray,
    cfg: OpticalConfig,
    defocus_nm: float = 0.0,
) -> np.ndarray:
    """Incoherent limit: dense fill of the full pupil (sigma 0..1)."""
    return abbe_image(mask, cfg, defocus_nm, source=incoherent_source())


def tcc_image(
    mask: Mask | Dict[str, Any] | np.ndarray,
    cfg: OpticalConfig,
    defocus_nm: float = 0.0,
    *,
    n_kernels: int = 20,
    spectrum_threshold: float = 1e-8,
    source: Source | None = None,
) -> np.ndarray:
    """Hopkins/TCC image using the strongest ``n_kernels`` eigenkernels.

    The TCC is built only over mask-spectrum frequencies with
    ``|T| > spectrum_threshold * max|T|`` and within the union of source-shifted
    pupils.  This is exact for the retained spectrum and keeps the
    eigendecomposition small.
    """
    m = _as_mask(mask)
    t = np.asarray(m.transmission)
    src = annular_source(cfg) if source is None else source
    grid = float(m.meta.get("grid_nm", 1.0))
    kmax = cfg.k_max

    if t.ndim == 1:
        n = t.size
        f = _fft_frequencies_1d(n, grid)
        T = np.fft.fft(t)
        support = (np.abs(T) > spectrum_threshold * max(np.max(np.abs(T)), 1e-30)) & (
            np.abs(f) <= (1.0 + cfg.sigma_outer) * kmax
        )
        idx = np.flatnonzero(support)
        if idx.size == 0:
            idx = np.array([0])
        A = np.empty((src.points.shape[0], idx.size), dtype=np.complex128)
        for s, ((sx, sy), _w) in enumerate(zip(src.points, src.weights)):
            A[s] = _pupil_array(f[idx], 0.0, cfg, defocus_nm, sx, sy)
        TCC = (A.conj().T * src.weights) @ A
        evals, evecs = np.linalg.eigh(TCC)
        order = np.argsort(evals)[::-1][:n_kernels]
        intensity = np.zeros(n, dtype=float)
        for k in order:
            lam = float(evals[k])
            if lam <= 1e-15:
                continue
            full = np.zeros(n, dtype=np.complex128)
            full[idx] = evecs[:, k]
            kernel = np.fft.ifft(T * full)
            intensity += lam * np.abs(kernel) ** 2
        return intensity

    ny, nx = t.shape
    fx, fy = _fft_frequencies_2d(t.shape, grid)
    T = np.fft.fft2(t)
    r2 = fx**2 + fy**2
    support = (
        np.abs(T) > spectrum_threshold * max(np.max(np.abs(T)), 1e-30)
    ) & (r2 <= ((1.0 + cfg.sigma_outer) * kmax) ** 2)
    iy, ix = np.nonzero(support)
    if iy.size == 0:
        iy, ix = np.array([0]), np.array([0])
    fx_s, fy_s = fx[iy, ix], fy[iy, ix]
    A = np.empty((src.points.shape[0], iy.size), dtype=np.complex128)
    for s, ((sx, sy), _w) in enumerate(zip(src.points, src.weights)):
        A[s] = _pupil_array(fx_s, fy_s, cfg, defocus_nm, sx, sy)
    TCC = (A.conj().T * src.weights) @ A
    evals, evecs = np.linalg.eigh(TCC)
    order = np.argsort(evals)[::-1][:n_kernels]
    intensity = np.zeros(t.shape, dtype=float)
    for k in order:
        lam = float(evals[k])
        if lam <= 1e-15:
            continue
        full = np.zeros(t.shape, dtype=np.complex128)
        full[iy, ix] = evecs[:, k]
        kernel = np.fft.ifft2(T * full)
        intensity += lam * np.abs(kernel) ** 2
    return intensity


def _roi(meta: Dict[str, Any], shape: Tuple[int, ...]) -> Tuple[slice, ...]:
    """Central region used for contrast / NILS reporting."""
    grid = float(meta.get("grid_nm", 1.0))
    n = shape[-1]
    ft = meta.get("feature_type", "line_space")
    cd = float(meta.get("cd_nm", 50.0))
    pitch = meta.get("pitch_nm")
    if ft == "line_space" and pitch:
        half = int(round(0.9 * float(pitch) / grid))
    elif ft == "isolated_line":
        half = int(round(max(3.0 * cd, 60.0) / grid))
    else:
        half = int(round(float(pitch or 2 * cd) / grid))
    half = max(2, min(half, n // 2 - 1))
    mid = n // 2
    sl = slice(mid - half, mid + half + 1)
    if len(shape) == 1:
        return (sl,)
    if ft == "contact_array":
        return (sl, sl)
    # 2-D array for a line pattern (not normally produced) -> use all rows.
    return (slice(None), sl)


def image_contrast(
    intensity: np.ndarray,
    meta: Dict[str, Any] | None = None,
    *,
    profile: np.ndarray | None = None,
) -> float:
    """Michelson contrast inside the central feature region."""
    arr = np.asarray(intensity, dtype=float)
    meta = meta or {}
    roi = _roi(meta, arr.shape)
    sub = arr[roi]
    if profile is not None:
        p = np.asarray(profile)[roi]
        weights = np.clip(p, 0.0, 1.0)
        if np.sum(weights) > 0:
            vals = sub[weights > 0.5]
            if vals.size < 4:
                vals = sub.ravel()
        else:
            vals = sub.ravel()
    else:
        vals = sub.ravel()
    imax = float(np.max(vals))
    imin = float(np.min(vals))
    denom = imax + imin
    return float((imax - imin) / denom) if denom > 0 else float("nan")


def defocus_contrast_scan(
    mask: Mask | Dict[str, Any] | np.ndarray,
    cfg: OpticalConfig,
    defocus_values_nm,
) -> np.ndarray:
    m = _as_mask(mask)
    out = []
    for z in np.asarray(defocus_values_nm, dtype=float):
        out.append(image_contrast(abbe_image(m, cfg, z), m.meta))
    return np.asarray(out)
