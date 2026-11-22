"""Differentiable (PyTorch) lithography model and mask/setpoint optimisation.

The surrogate is a 1-D cut through the pattern: the mask is rendered with
smooth sigmoidal edges (global CD bias and optional SRAF bars), imaged with the
same scalar Abbe sum as the NumPy model (reduced source sampling), blurred with
a Gaussian transfer function, developed with the same sigmoidal resist, and
measured with a soft 50%-crossing estimator

    CD = integral sigmoid((R(x)-0.5)/tau) dx

over one period (or the whole field for an isolated line).  For a contact the
profile is inverted (a cleared hole) and the same 1-D cut is used.  The model
is a design surrogate: the optimised mask and setpoint are always re-evaluated
with the full NumPy FEM and metrology before being reported.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any, Dict, Sequence

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

from .config import LithoConfig, OpticalConfig, OptimConfig, ResistConfig
from .imaging import annular_source
from .masks import Mask, with_bias, with_sraf
from .patterns import PatternSpec, get_pattern

torch.set_grad_enabled(True)


@dataclass
class SurrogateSpec:
    pattern_name: str
    feature_type: str          # line_space / isolated_line / contact_array_1d
    pitch_nm: float | None
    field_nm: float
    grid_nm: float
    n_samples: int
    cd0_nm: float
    dark_t: float
    sraf_t: float
    tone: str
    psm: str
    periodic: bool


def build_surrogate_spec(pattern_name: str, cfg: LithoConfig) -> SurrogateSpec:
    spec = get_pattern(pattern_name)
    if spec.feature_type == "line_space":
        field = spec.builder_kwargs["pitch_nm"] * spec.builder_kwargs["n_periods"]
        ft = "line_space"
        pitch = spec.builder_kwargs["pitch_nm"]
        periodic = True
    elif spec.feature_type == "isolated_line":
        field = spec.builder_kwargs["field_nm"]
        ft = "isolated_line"
        pitch = None
        periodic = False
    elif spec.feature_type == "contact_array":
        # 1-D cut through a dark-field contact array: clear opening in an
        # opaque background, same pitch and CD.
        pitch = spec.builder_kwargs["pitch_nm"]
        field = pitch * 4.0
        ft = "contact_array_1d"
        periodic = True
    else:
        raise ValueError(f"unsupported feature type {spec.feature_type}")
    grid = float(spec.builder_kwargs.get("grid_nm", 1.0))
    n = int(round(field / grid))
    dark_t = -0.245 if spec.psm != "binary" else 0.0
    return SurrogateSpec(
        pattern_name=pattern_name,
        feature_type=ft,
        pitch_nm=None if pitch is None else float(pitch),
        field_nm=float(n * grid),
        grid_nm=grid,
        n_samples=n,
        cd0_nm=float(spec.target_cd_nm),
        dark_t=float(dark_t),
        sraf_t=float(dark_t),
        tone="dark_field" if spec.feature_type == "contact_array" else "clear_field",
        psm=spec.psm,
        periodic=periodic,
    )


class TorchModel:
    """Differentiable 1-D cut model with a reduced but identical Abbe sum."""

    def __init__(
        self,
        pattern_name: str,
        cfg: LithoConfig,
        *,
        resist_threshold: float | None = None,
        n_source_radial: int = 4,
        n_source_angular: int = 12,
        window_grid: int | None = None,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        self.pattern_name = pattern_name
        self.cfg = cfg
        self.spec: PatternSpec = get_pattern(pattern_name)
        self.surr = build_surrogate_spec(pattern_name, cfg)
        self.dtype = dtype
        self.optical = cfg.optical
        self.optim = cfg.optim
        self.resist = cfg.resist
        if resist_threshold is not None:
            self.resist = replace(self.resist, threshold=float(resist_threshold))
        self.softness_nm = float(cfg.optim.softness_nm)
        self.tau_cd = 0.05
        self.tau_spec = 0.30
        self.target_cd_nm = float(self.spec.target_cd_nm)
        self.tol_nm = abs(self.target_cd_nm * cfg.optim.cd_tol_pct / 100.0)
        self.lambda_var = float(cfg.optim.lambda_cd_var)
        self.lambda_area = float(cfg.optim.lambda_window_area)
        self.dose_span_pct = 2.0 * cfg.optim.window_dose_halfwidth_pct
        self.focus_span_nm = 2.0 * cfg.optim.window_focus_halfwidth_nm
        self.window_grid = int(
            window_grid
            if window_grid is not None
            else (5 if self.surr.feature_type == "contact_array_1d" else cfg.optim.window_grid)
        )
        self.n_samples = self.surr.n_samples
        self.grid = self.surr.grid_nm
        self.N = self.n_samples
        self.cd_offset = 0.0

        # Grid and frequencies (cycles/nm).
        x = (np.arange(self.N) - self.N // 2).astype(np.float64) * self.grid
        self.x = torch.tensor(x, dtype=dtype)
        self.x_np = x
        self.fx_np = np.fft.fftfreq(self.N, d=self.grid)
        self.fx = torch.tensor(self.fx_np, dtype=dtype)

        src = annular_source(cfg.optical, n_source_radial, n_source_angular)
        self.sx_np = np.asarray(src.points[:, 0])
        self.sy_np = np.asarray(src.points[:, 1])
        self.w_np = np.asarray(src.weights)
        self.sx = torch.tensor(self.sx_np, dtype=dtype)
        self.sy = torch.tensor(self.sy_np, dtype=dtype)
        self.w = torch.tensor(self.w_np, dtype=dtype)
        self.kmax = float(self.optical.k_max)
        self.lam = float(self.optical.wavelength_nm)
        self.n_imm = float(self.optical.immersion_index)

        # Gaussian acid-diffusion transfer function.
        sigma = float(self.resist.acid_diffusion_sigma_nm)
        G = np.exp(-2.0 * np.pi**2 * sigma**2 * self.fx_np**2)
        self.G_np = G
        self.G = torch.tensor(G, dtype=dtype)

        # CD window: the central main feature only.  This keeps assist bars
        # out of the soft-CD integral while the imaging still includes them.
        if self.surr.feature_type == "contact_array_1d":
            p = int(round(self.surr.pitch_nm / self.grid))
            start = self.N // 2 - p // 2
            self.cd_start, self.cd_end = start, start + p
        else:
            max_bias = max(abs(float(v)) for v in self.spec.bias_range_nm)
            half_nm = 0.5 * self.surr.cd0_nm + max_bias + 4.0
            hw = int(round(half_nm / self.grid))
            self.cd_start = self.N // 2 - hw
            self.cd_end = self.N // 2 + hw + 1
        self.period_px = self.cd_end - self.cd_start

        # Corner and soft-window stencil.
        pts = []
        for dz in self.optim.corner_dose_offsets_pct:
            for fz in self.optim.corner_focus_offsets_nm:
                pts.append((float(dz), float(fz)))
        self.n_corners = len(pts)
        wg = self.window_grid
        for dz in np.linspace(-self.dose_span_pct / 2, self.dose_span_pct / 2, wg):
            for fz in np.linspace(-self.focus_span_nm / 2, self.focus_span_nm / 2, wg):
                pts.append((float(dz), float(fz)))
        self.points_np = np.asarray(pts, dtype=np.float64)
        uniq, inv = np.unique(self.points_np[:, 1], return_inverse=True)
        self.unique_focus_np = uniq
        self.inverse_np = inv.astype(np.int64)
        self.unique_focus = torch.tensor(uniq, dtype=dtype)
        self.inverse = torch.tensor(inv.astype(np.int64))
        self.dose_offsets = torch.tensor(self.points_np[:, 0] / 100.0, dtype=dtype)
        self.focus_offsets = torch.tensor(self.points_np[:, 1], dtype=dtype)

        # Parameter bounds from the pattern definition.
        self.bounds = {
            "dose": (0.90, 1.10),
            "focus": (-110.0, 110.0),
            "bias": tuple(float(v) for v in self.spec.bias_range_nm),
            "sraf_width": tuple(float(v) for v in (self.spec.sraf_width_range_nm or (0.0, 0.0))),
            "sraf_offset": tuple(float(v) for v in (self.spec.sraf_offset_range_nm or (0.0, 0.0))),
        }

    # ------------------------------------------------------------------ mask
    def render_mask(self, bias_nm, sraf_width_nm, sraf_offset_nm):
        half = 0.5 * (self.surr.cd0_nm + bias_nm)
        if self.surr.periodic and self.surr.pitch_nm:
            p = self.surr.pitch_nm
            u = torch.remainder(self.x + p / 2, p) - p / 2
        else:
            u = self.x
        soft = self.softness_nm
        main = torch.sigmoid((half - u.abs()) / soft)
        if self.surr.feature_type == "line_space" or self.surr.feature_type == "isolated_line":
            t = 1.0 + main * (self.surr.dark_t - 1.0)
        else:  # 1-D cut through a dark-field contact array
            t = self.surr.dark_t + main * (1.0 - self.surr.dark_t)
        sraf_ok = (
            self.spec.sraf_width_range_nm is not None
            and self.surr.feature_type != "contact_array_1d"
        )
        if sraf_ok:
            d = half + sraf_offset_nm + 0.5 * sraf_width_nm
            bar = torch.sigmoid(
                (0.5 * sraf_width_nm - (u.abs() - d).abs()) / soft
            )
            t = t + bar * (self.surr.sraf_t - t)
        return t

    def render_mask_np(self, bias_nm: float, sraf_width_nm: float, sraf_offset_nm: float) -> np.ndarray:
        half = 0.5 * (self.surr.cd0_nm + bias_nm)
        if self.surr.periodic and self.surr.pitch_nm:
            p = self.surr.pitch_nm
            u = np.mod(self.x_np + p / 2, p) - p / 2
        else:
            u = self.x_np
        soft = self.softness_nm
        main = expit((half - np.abs(u)) / soft)
        if self.surr.feature_type in ("line_space", "isolated_line"):
            t = 1.0 + main * (self.surr.dark_t - 1.0)
        else:
            t = self.surr.dark_t + main * (1.0 - self.surr.dark_t)
        sraf_ok = (
            self.spec.sraf_width_range_nm is not None
            and self.surr.feature_type != "contact_array_1d"
        )
        if sraf_ok:
            d = half + sraf_offset_nm + 0.5 * sraf_width_nm
            bar = expit((0.5 * sraf_width_nm - np.abs(np.abs(u) - d)) / soft)
            t = t + bar * (self.surr.sraf_t - t)
        return t.astype(np.float64)

    # --------------------------------------------------------------- imaging
    def pupil(self, focus_unique: torch.Tensor) -> torch.Tensor:
        kmax, lam, n = self.kmax, self.lam, self.n_imm
        r2 = (self.fx.view(1, 1, -1) + self.sx.view(1, -1, 1) * kmax) ** 2 + (
            self.sy.view(1, -1, 1) * kmax
        ) ** 2
        inside = r2 <= kmax**2
        arg = torch.clamp(n * n - lam * lam * r2, min=1e-12)
        phase = (2.0 * np.pi / lam) * focus_unique.view(-1, 1, 1) * (n - torch.sqrt(arg))
        zero = torch.zeros_like(phase, dtype=torch.complex128 if phase.dtype == torch.float64 else torch.complex64)
        return torch.where(inside, torch.exp(1j * phase.to(zero.dtype)), zero)

    def aerial(self, t, focus_unique: torch.Tensor) -> torch.Tensor:
        T = torch.fft.fft(t)
        P = self.pupil(focus_unique)
        E = torch.fft.ifft(T.view(1, 1, -1) * P, dim=-1)
        return (self.w.view(1, -1, 1) * E.abs() ** 2).sum(dim=1)

    def aerial_np(self, t: np.ndarray, focus_unique: np.ndarray) -> np.ndarray:
        T = np.fft.fft(t)
        kmax, lam, n = self.kmax, self.lam, self.n_imm
        out = []
        for z in focus_unique:
            r2 = (self.fx_np[None, :] + self.sx_np[:, None] * kmax) ** 2 + (
                self.sy_np[:, None] * kmax
            ) ** 2
            inside = r2 <= kmax**2
            arg = np.clip(n * n - lam * lam * r2, 1e-12, None)
            phase = (2.0 * np.pi / lam) * z * (n - np.sqrt(arg))
            P = np.where(inside, np.exp(1j * phase), 0.0)
            E = np.fft.ifft(T[None, :] * P, axis=-1)
            out.append((self.w_np[:, None] * np.abs(E) ** 2).sum(axis=0))
        return np.asarray(out)

    def blur(self, intensity):
        return torch.fft.ifft(
            torch.fft.fft(intensity, dim=-1) * self.G.view(1, -1), dim=-1
        ).real

    def resist_profile(self, intensity, dose):
        ratio = torch.clamp(
            intensity * dose.view(-1, 1) / self.resist.threshold, min=1e-12
        )
        return torch.sigmoid(-self.resist.contrast_n * torch.log(ratio))

    def resist_profile_np(self, intensity: np.ndarray, dose: np.ndarray) -> np.ndarray:
        ratio = np.maximum(
            intensity * dose[:, None] / self.resist.threshold, 1e-12
        )
        return expit(-self.resist.contrast_n * np.log(ratio))

    def soft_cd(self, profile) -> torch.Tensor:
        if self.surr.feature_type == "contact_array_1d":
            w = torch.sigmoid((0.5 - profile) / self.tau_cd)
        else:
            w = torch.sigmoid((profile - 0.5) / self.tau_cd)
        core = w[:, self.cd_start:self.cd_end]
        return core.sum(dim=-1) * self.grid

    def soft_cd_np(self, profile: np.ndarray) -> np.ndarray:
        if self.surr.feature_type == "contact_array_1d":
            w = expit((0.5 - profile) / self.tau_cd)
        else:
            w = expit((profile - 0.5) / self.tau_cd)
        core = w[:, self.cd_start:self.cd_end]
        return core.sum(axis=-1) * self.grid

    def calibrate_offset(
        self,
        dose: float = 1.0,
        focus_nm: float = 0.0,
        bias_nm: float = 0.0,
        sraf_width_nm: float = 0.0,
        sraf_offset_nm: float = 0.0,
    ) -> float:
        with torch.no_grad():
            raw = self.cd_raw(
                torch.tensor(dose, dtype=self.dtype),
                torch.tensor(focus_nm, dtype=self.dtype),
                bias_nm,
                sraf_width_nm,
                sraf_offset_nm,
            )
        self.cd_offset = float(self.target_cd_nm - raw)
        return self.cd_offset

    def cd_raw(
        self, dose, focus_nm, bias_nm, sraf_width_nm, sraf_offset_nm
    ) -> float:
        bias = torch.as_tensor(bias_nm, dtype=self.dtype)
        w = torch.as_tensor(sraf_width_nm, dtype=self.dtype)
        o = torch.as_tensor(sraf_offset_nm, dtype=self.dtype)
        t = self.render_mask(bias, w, o)
        I = self.aerial(t, torch.stack([focus_nm]))
        R = self.resist_profile(self.blur(I), torch.stack([dose]))
        return float((self.soft_cd(R) + self.cd_offset)[0])

    # ---------------------------------------------------------------- losses
    def stencil_cd(self, dose, focus_nm, bias_nm, sraf_width_nm, sraf_offset_nm):
        t = self.render_mask(bias_nm, sraf_width_nm, sraf_offset_nm)
        focus_unique = focus_nm + self.unique_focus
        I = self.aerial(t, focus_unique)
        I_points = I[self.inverse]
        dose_points = dose * (1.0 + self.dose_offsets)
        R = self.resist_profile(self.blur(I_points), dose_points)
        return self.soft_cd(R) + self.cd_offset

    def loss(
        self,
        dose,
        focus_nm,
        bias_nm,
        sraf_width_nm,
        sraf_offset_nm,
        *,
        return_parts: bool = False,
    ):
        cd = self.stencil_cd(dose, focus_nm, bias_nm, sraf_width_nm, sraf_offset_nm)
        cd_c = cd[: self.n_corners]
        cd_w = cd[self.n_corners:]
        err = cd_c - self.target_cd_nm
        var = err.var(unbiased=False)
        spec = torch.sigmoid((self.tol_nm - (cd_w - self.target_cd_nm).abs()) / self.tau_spec)
        area = spec.mean() * self.dose_span_pct * self.focus_span_nm
        loss = err.pow(2).mean() + self.lambda_var * var - self.lambda_area * area
        if not return_parts:
            return loss
        return {
            "loss": loss,
            "cd_corners": cd_c,
            "cd_window": cd_w,
            "area": area,
            "spec_fraction": spec.mean(),
            "cd_error_mean_nm": err.mean(),
            "cd_error_rms_nm": torch.sqrt(err.pow(2).mean()),
        }

    def numpy_loss(self, params: Dict[str, float], return_parts: bool = False):
        t = self.render_mask_np(
            params["bias_nm"], params["sraf_width_nm"], params["sraf_offset_nm"]
        )
        focus_unique = params["focus_nm"] + self.unique_focus_np
        I = self.aerial_np(t, focus_unique)
        I_points = I[self.inverse_np]
        doses = params["dose"] * (1.0 + self.points_np[:, 0] / 100.0)
        Iblur = np.fft.ifft(
            np.fft.fft(I_points, axis=-1) * self.G_np[None, :], axis=-1
        ).real
        R = self.resist_profile_np(Iblur, doses)
        cd = self.soft_cd_np(R) + self.cd_offset
        cd_c = cd[: self.n_corners]
        cd_w = cd[self.n_corners:]
        err = cd_c - self.target_cd_nm
        var = np.var(err)
        spec = expit((self.tol_nm - np.abs(cd_w - self.target_cd_nm)) / self.tau_spec)
        area = float(spec.mean() * self.dose_span_pct * self.focus_span_nm)
        loss = float(np.mean(err**2) + self.lambda_var * var - self.lambda_area * area)
        if not return_parts:
            return loss
        return {
            "loss": loss,
            "cd_corners": cd_c,
            "cd_window": cd_w,
            "area": area,
            "spec_fraction": float(spec.mean()),
        }


def _surrogate_threshold(pattern_name: str, cfg: LithoConfig) -> float:
    """Resist threshold for the 1-D contact-cut surrogate.

    A 2-D contact hole and a 1-D clear cut have different absolute intensity
    scales; calibrating the cut separately keeps its nominal CD on target.
    """
    spec = get_pattern(pattern_name)
    if spec.feature_type != "contact_array":
        from .experiments import resolve_threshold

        return resolve_threshold(pattern_name, cfg)[0]
    from .calibrate import calibrate_threshold
    from .masks import Mask, _interval_coverage, _pixel_axis

    pitch = float(spec.builder_kwargs["pitch_nm"])
    cd = float(spec.target_cd_nm)
    grid = float(spec.builder_kwargs.get("grid_nm", 1.0))
    field = pitch * 4.0
    n = int(round(field / grid))
    x = _pixel_axis(n, grid)
    cov = np.zeros(n)
    for j in range(4):
        c = -0.5 * field + (j + 0.5) * pitch
        cov = np.maximum(cov, _interval_coverage(x, c, cd, grid))
    dark_t = -0.245 if spec.psm != "binary" else 0.0
    t = dark_t + cov * (1.0 - dark_t)
    mask = Mask(t, {
        "grid_nm": grid,
        "feature_type": "contact_array",
        "pitch_nm": pitch,
        "periodic": True,
        "cd_nm": cd,
        "target_cd_nm": cd,
        "psm": spec.psm,
    })
    cal = calibrate_threshold(mask, cfg.optical, cfg.resist, cd)
    return float(cal["threshold"])


def build_torch_model(
    pattern_name: str,
    cfg: LithoConfig,
    *,
    threshold: float | None = None,
    n_source_radial: int = 4,
    n_source_angular: int = 12,
    window_grid: int | None = None,
    dtype: torch.dtype = torch.float64,
) -> TorchModel:
    if threshold is None:
        try:
            threshold = _surrogate_threshold(pattern_name, cfg)
        except Exception:
            threshold = None
    return TorchModel(
        pattern_name,
        cfg,
        resist_threshold=threshold,
        n_source_radial=n_source_radial,
        n_source_angular=n_source_angular,
        window_grid=window_grid,
        dtype=dtype,
    )


# ---------------------------------------------------------------- gradients
def verify_gradients(
    model: TorchModel | None = None,
    *,
    cfg: LithoConfig | None = None,
    dose: float = 1.0,
    focus_nm: float = 20.0,
    bias_nm: float = 0.0,
    sraf_width_nm: float = 14.0,
    sraf_offset_nm: float = 50.0,
) -> Dict[str, Any]:
    """Autograd vs central finite differences of the NumPy surrogate."""
    cfg = cfg or LithoConfig()
    model = model or build_torch_model("semi_isolated_50nm", cfg)
    model.calibrate_offset(dose, focus_nm, bias_nm, sraf_width_nm, sraf_offset_nm)
    names = ["dose", "focus_nm", "bias_nm"]
    if model.spec.sraf_width_range_nm is not None:
        names += ["sraf_width_nm", "sraf_offset_nm"]
    values = {
        "dose": dose,
        "focus_nm": focus_nm,
        "bias_nm": bias_nm,
        "sraf_width_nm": sraf_width_nm,
        "sraf_offset_nm": sraf_offset_nm,
    }
    steps = {
        "dose": 2e-4,
        "focus_nm": 2e-3,
        "bias_nm": 2e-3,
        "sraf_width_nm": 2e-2,
        "sraf_offset_nm": 2e-2,
    }
    tensors = {}
    for k in names:
        tensors[k] = torch.tensor(float(values[k]), dtype=model.dtype, requires_grad=True)
    all_tensors = {
        "dose": torch.tensor(float(dose), dtype=model.dtype),
        "focus_nm": torch.tensor(float(focus_nm), dtype=model.dtype),
        "bias_nm": torch.tensor(float(bias_nm), dtype=model.dtype),
        "sraf_width_nm": torch.tensor(float(sraf_width_nm), dtype=model.dtype),
        "sraf_offset_nm": torch.tensor(float(sraf_offset_nm), dtype=model.dtype),
    }
    all_tensors.update(tensors)
    loss_t = model.loss(**all_tensors)
    grads = torch.autograd.grad(loss_t, [tensors[k] for k in names])
    loss_np = model.numpy_loss(values)
    fd = {}
    for k in names:
        h = steps[k]
        pp = dict(values)
        pm = dict(values)
        pp[k] += h
        pm[k] -= h
        fd[k] = (model.numpy_loss(pp) - model.numpy_loss(pm)) / (2 * h)
    auto = {k: float(g.detach()) for k, g in zip(names, grads)}
    rel = {}
    for k in names:
        denom = max(abs(fd[k]), 1e-8)
        rel[k] = abs(auto[k] - fd[k]) / denom
    return {
        "params": values,
        "steps": steps,
        "autograd": auto,
        "finite_difference": {k: float(v) for k, v in fd.items()},
        "relative_error": rel,
        "max_relative_error": float(max(rel.values())),
        "loss_torch": float(loss_t.detach()),
        "loss_numpy": float(loss_np),
        "loss_abs_difference": abs(float(loss_t.detach()) - float(loss_np)),
        "cd_offset_nm": float(model.cd_offset),
        "raw_soft_cd_at_nominal_nm": float(
            model.target_cd_nm - model.cd_offset
        ),
    }


# --------------------------------------------------------------- optimisers
def _clamp_(t: torch.Tensor, lo: float, hi: float) -> None:
    with torch.no_grad():
        t.clamp_(lo, hi)


def optimize_setpoint(
    model: TorchModel,
    *,
    dose0: float = 1.0,
    focus0_nm: float = 0.0,
    bias_nm: float = 0.0,
    sraf_width_nm: float = 0.0,
    sraf_offset_nm: float = 0.0,
    iterations: int | None = None,
    lr_dose: float = 0.003,
    lr_focus: float = 0.20,
    seed: int = 2026,
) -> Dict[str, Any]:
    iters = int(iterations or model.optim.iterations)
    torch.manual_seed(seed)
    model.calibrate_offset(dose0, focus0_nm, bias_nm, sraf_width_nm, sraf_offset_nm)
    dose = torch.tensor(dose0, dtype=model.dtype, requires_grad=True)
    focus = torch.tensor(focus0_nm, dtype=model.dtype, requires_grad=True)
    bias = torch.tensor(float(bias_nm), dtype=model.dtype)
    sw = torch.tensor(float(sraf_width_nm), dtype=model.dtype)
    so = torch.tensor(float(sraf_offset_nm), dtype=model.dtype)
    opt = torch.optim.Adam(
        [
            {"params": [dose], "lr": lr_dose},
            {"params": [focus], "lr": lr_focus},
        ]
    )
    dlo, dhi = model.bounds["dose"]
    flo, fhi = model.bounds["focus"]
    with torch.no_grad():
        initial = float(model.loss(dose, focus, bias, sw, so))
    best = {
        "loss": initial,
        "dose": dose0,
        "focus_nm": focus0_nm,
        "iteration": -1,
    }
    history = []
    t0 = time.perf_counter()
    for it in range(iters):
        opt.zero_grad()
        loss = model.loss(dose, focus, bias, sw, so)
        loss.backward()
        opt.step()
        _clamp_(dose, dlo, dhi)
        _clamp_(focus, flo, fhi)
        with torch.no_grad():
            cur = float(model.loss(dose, focus, bias, sw, so))
        history.append(
            {"iteration": it, "loss": cur, "dose": float(dose.detach()), "focus_nm": float(focus.detach())}
        )
        if cur < best["loss"]:
            best = {
                "loss": cur,
                "dose": float(dose.detach()),
                "focus_nm": float(focus.detach()),
                "iteration": it,
            }
        if not np.isfinite(cur):
            break
    runtime = time.perf_counter() - t0
    return {
        "dose": best["dose"],
        "focus_nm": best["focus_nm"],
        "initial_loss": float(initial),
        "final_loss": float(best["loss"]),
        "best_iteration": int(best["iteration"]),
        "iterations": len(history),
        "runtime_s": float(runtime),
        "optimizer": "Adam",
        "history": history,
        "bounds": {"dose": [dlo, dhi], "focus_nm": [flo, fhi]},
    }


def _lbfgsb_mask(
    model: TorchModel,
    dose: float,
    focus_nm: float,
    x0: Sequence[float],
    bounds: Sequence[tuple[float, float]],
    *,
    maxiter: int = 60,
) -> Dict[str, Any]:
    d_t = torch.tensor(float(dose), dtype=model.dtype)
    f_t = torch.tensor(float(focus_nm), dtype=model.dtype)

    def fun(x):
        b = torch.tensor(float(x[0]), dtype=model.dtype, requires_grad=True)
        w = torch.tensor(float(x[1]), dtype=model.dtype, requires_grad=True)
        o = torch.tensor(float(x[2]), dtype=model.dtype, requires_grad=True)
        loss = model.loss(d_t, f_t, b, w, o)
        loss.backward()
        return float(loss), np.array([float(b.grad), float(w.grad), float(o.grad)])

    res = minimize(
        fun,
        np.asarray(x0, dtype=float),
        method="L-BFGS-B",
        jac=True,
        bounds=list(bounds),
        options={"maxiter": int(maxiter), "ftol": 1e-12, "gtol": 1e-9},
    )
    return {
        "bias_nm": float(res.x[0]),
        "sraf_width_nm": float(res.x[1]),
        "sraf_offset_nm": float(res.x[2]),
        "loss": float(res.fun),
        "nit": int(getattr(res, "nit", 0)),
        "success": bool(res.success),
        "message": str(res.message),
    }


def optimize_mask(
    model: TorchModel,
    *,
    dose: float,
    focus_nm: float,
    bias0_nm: float = 0.0,
    sraf_width0_nm: float | None = None,
    sraf_offset0_nm: float | None = None,
    iterations: int | None = None,
    lr_bias: float = 0.02,
    lr_width: float = 0.10,
    lr_offset: float = 0.20,
    use_lbfgsb: bool = False,
    seed: int = 2026,
) -> Dict[str, Any]:
    iters = int(iterations or model.optim.iterations)
    torch.manual_seed(seed)
    sraf_ok = model.spec.sraf_width_range_nm is not None
    if sraf_ok:
        wlo, whi = model.bounds["sraf_width"]
        olo, ohi = model.bounds["sraf_offset"]
        w0 = 0.0 if sraf_width0_nm is None else float(sraf_width0_nm)
        o0 = 0.5 * (olo + ohi) if sraf_offset0_nm is None else float(sraf_offset0_nm)
    else:
        wlo = whi = w0 = 0.0
        olo = ohi = o0 = 0.0
    model.calibrate_offset(dose, focus_nm, bias0_nm, w0, o0)
    bias = torch.tensor(float(bias0_nm), dtype=model.dtype, requires_grad=True)
    width = torch.tensor(float(w0), dtype=model.dtype, requires_grad=sraf_ok)
    off = torch.tensor(float(o0), dtype=model.dtype, requires_grad=sraf_ok)
    d_t = torch.tensor(float(dose), dtype=model.dtype)
    f_t = torch.tensor(float(focus_nm), dtype=model.dtype)
    groups = [{"params": [bias], "lr": lr_bias}]
    if sraf_ok:
        groups += [
            {"params": [width], "lr": lr_width},
            {"params": [off], "lr": lr_offset},
        ]
    opt = torch.optim.Adam(groups)
    blo, bhi = model.bounds["bias"]
    with torch.no_grad():
        initial = float(model.loss(d_t, f_t, bias, width, off))
    best = {"loss": initial, "bias_nm": bias0_nm, "sraf_width_nm": w0,
            "sraf_offset_nm": o0, "iteration": -1}
    history = []
    t0 = time.perf_counter()
    for it in range(iters):
        opt.zero_grad()
        loss = model.loss(d_t, f_t, bias, width, off)
        loss.backward()
        opt.step()
        _clamp_(bias, blo, bhi)
        if sraf_ok:
            _clamp_(width, wlo, whi)
            _clamp_(off, olo, ohi)
        with torch.no_grad():
            cur = float(model.loss(d_t, f_t, bias, width, off))
        history.append(
            {
                "iteration": it,
                "loss": cur,
                "bias_nm": float(bias.detach()),
                "sraf_width_nm": float(width.detach()),
                "sraf_offset_nm": float(off.detach()),
            }
        )
        if cur < best["loss"]:
            best = {
                "loss": cur,
                "bias_nm": float(bias.detach()),
                "sraf_width_nm": float(width.detach()),
                "sraf_offset_nm": float(off.detach()),
                "iteration": it,
            }
        if not np.isfinite(cur):
            break
    runtime = time.perf_counter() - t0
    used = "Adam"
    lbfgs = None
    if use_lbfgsb or not (np.isfinite(best["loss"]) and best["loss"] < initial):
        bounds = [(blo, bhi), (wlo, whi), (olo, ohi)]
        x0 = [best["bias_nm"], best["sraf_width_nm"], best["sraf_offset_nm"]]
        try:
            lbfgs = _lbfgsb_mask(model, dose, focus_nm, x0, bounds)
            if lbfgs["loss"] < best["loss"]:
                best.update(
                    {
                        "loss": lbfgs["loss"],
                        "bias_nm": lbfgs["bias_nm"],
                        "sraf_width_nm": lbfgs["sraf_width_nm"],
                        "sraf_offset_nm": lbfgs["sraf_offset_nm"],
                    }
                )
                used = "Adam + L-BFGS-B"
        except Exception as exc:  # pragma: no cover - numerical fallback
            lbfgs = {"error": str(exc)}
    return {
        "bias_nm": best["bias_nm"],
        "sraf_width_nm": best["sraf_width_nm"],
        "sraf_offset_nm": best["sraf_offset_nm"],
        "initial_loss": float(initial),
        "final_loss": float(best["loss"]),
        "best_iteration": int(best["iteration"]),
        "iterations": len(history),
        "runtime_s": float(runtime),
        "optimizer": used,
        "history": history,
        "lbfgsb": lbfgs,
        "bounds": {
            "bias_nm": [blo, bhi],
            "sraf_width_nm": [wlo, whi],
            "sraf_offset_nm": [olo, ohi],
        },
    }


def build_optimized_mask(
    pattern_name: str,
    cfg: LithoConfig,
    *,
    bias_nm: float,
    sraf_width_nm: float = 0.0,
    sraf_offset_nm: float = 0.0,
) -> Mask:
    spec = get_pattern(pattern_name)
    mask = spec.build()
    if abs(bias_nm) > 1e-12:
        mask = with_bias(mask, float(bias_nm))
    if spec.sraf_width_range_nm is not None and sraf_width_nm > 0:
        mask = with_sraf(mask, float(sraf_width_nm), float(sraf_offset_nm))
    meta = dict(mask.meta)
    meta["optimized"] = {
        "bias_nm": float(bias_nm),
        "sraf_width_nm": float(sraf_width_nm),
        "sraf_offset_nm": float(sraf_offset_nm),
    }
    return Mask(mask.transmission, meta)


def optimize_pattern(
    pattern_name: str,
    cfg: LithoConfig,
    *,
    baseline_fem=None,
    baseline_yield: Dict[str, Any] | None = None,
    doses: Sequence[float] | None = None,
    focus: Sequence[float] | None = None,
    seed: int = 2026,
    iterations: int | None = None,
    n_samples_yield: int | None = None,
    verification_fraction: float = 0.0,
    mask_cd_offsets: Sequence[float] | None = (-3.0, 0.0, 3.0),
    target_override: float | None = None,
    save_fem: str | None = None,
) -> Dict[str, Any]:
    """Full two-stage optimisation followed by NumPy FEM/yield re-evaluation."""
    from .calibrate import calibrate_threshold
    from .experiments import build_fem_from_mask, fem_metrics
    from .window import FEM
    from .yield_model import monte_carlo_yield

    t_all = time.perf_counter()
    spec = get_pattern(pattern_name)
    target = float(target_override if target_override is not None else spec.target_cd_nm)
    model = build_torch_model(pattern_name, cfg)
    stage1 = optimize_setpoint(model, iterations=iterations, seed=seed)
    stage2 = optimize_mask(
        model,
        dose=stage1["dose"],
        focus_nm=stage1["focus_nm"],
        iterations=iterations,
        seed=seed,
    )
    mask_opt = build_optimized_mask(
        pattern_name,
        cfg,
        bias_nm=stage2["bias_nm"],
        sraf_width_nm=stage2["sraf_width_nm"],
        sraf_offset_nm=stage2["sraf_offset_nm"],
    )
    # Re-target the real resist threshold at the optimised setpoint and mask.
    threshold_used = float(model.resist.threshold)
    calibration_error = None
    try:
        cal = calibrate_threshold(
            mask_opt,
            cfg.optical,
            cfg.resist,
            target,
            dose=stage1["dose"],
            focus_nm=stage1["focus_nm"],
        )
        threshold_used = float(cal["threshold"])
        calibration_error = float(cal["roundtrip_error_nm"])
    except Exception as exc:  # pragma: no cover - numerical fallback
        calibration_error = f"fallback: {exc}"
    resist_opt = replace(cfg.resist, threshold=threshold_used)
    proc = cfg.process
    meta = {
        "pattern": pattern_name,
        "target_cd_nm": target,
        "cd_tolerance_pct": spec.cd_tolerance_pct,
        "nominal_dose": float(stage1["dose"]),
        "nominal_focus_nm": float(stage1["focus_nm"]),
        "calibrated_threshold": threshold_used,
        "threshold_source": "optimized-design recalibration",
        "process": proc.to_dict(),
        "optimized_mask": {
            "bias_nm": float(stage2["bias_nm"]),
            "sraf_width_nm": float(stage2["sraf_width_nm"]),
            "sraf_offset_nm": float(stage2["sraf_offset_nm"]),
        },
        "surrogate_threshold": float(model.resist.threshold),
        "surrogate_cd_offset_nm": float(model.cd_offset),
    }
    if doses is None or focus is None:
        if baseline_fem is None:
            raise ValueError("either a baseline FEM or doses/focus grids are required")
        doses = baseline_fem.doses
        focus = baseline_fem.focus
    fem_opt = build_fem_from_mask(
        mask_opt,
        cfg,
        resist_opt,
        doses,
        focus,
        meta=meta,
        mask_cd_offsets=mask_cd_offsets,
        model="develop",
    )
    fem_opt_file = None
    if save_fem:
        fem_opt.save(save_fem)
        fem_opt_file = str(save_fem)
    metrics_opt = fem_metrics(fem_opt)
    if baseline_fem is None:
        baseline_fem = build_fem_from_mask(
            get_pattern(pattern_name).build(),
            cfg,
            replace(cfg.resist, threshold=model.resist.threshold),
            doses,
            focus,
            meta={"pattern": pattern_name, "target_cd_nm": target,
                  "cd_tolerance_pct": spec.cd_tolerance_pct,
                  "nominal_dose": 1.0, "nominal_focus_nm": 0.0,
                  "process": proc.to_dict()},
            mask_cd_offsets=mask_cd_offsets,
            model="develop",
        )
    metrics_base = fem_metrics(baseline_fem)
    sigmas = {
        "dose_pct": proc.dose_3sigma_pct,
        "focus_nm": proc.focus_3sigma_nm,
        "mask_cd_nm": proc.mask_cd_3sigma_nm,
        "threshold_pct": proc.threshold_3sigma_pct,
        "topography_nm": proc.topography_nm,
        "tilt_nm_per_mm": proc.tilt_nm_per_mm,
    }
    n_yield = int(
        n_samples_yield
        if n_samples_yield is not None
        else (baseline_yield or {}).get("n_samples", 20000)
    )
    if baseline_yield is None:
        baseline_yield = monte_carlo_yield(
            baseline_fem,
            sigmas,
            n_samples=n_yield,
            seed=seed,
            verification_fraction=verification_fraction,
        )
    mc_after = monte_carlo_yield(
        fem_opt,
        sigmas,
        n_samples=n_yield,
        seed=seed,
        nominal_dose=float(stage1["dose"]),
        nominal_focus_nm=float(stage1["focus_nm"]),
        verification_fraction=verification_fraction,
    )
    metrics = [
        "dof_at_5pct_el_nm",
        "el_at_100nm_dof_pct",
        "rect_area_pct_nm",
        "ellipse_area_pct_nm",
        "meef",
        "cd_sigma_nm",
        "yield",
    ]
    deltas: Dict[str, Any] = {}
    for key in metrics:
        if key == "yield":
            before = float(baseline_yield.get("yield", np.nan))
            after = float(mc_after.get("yield", np.nan))
        elif key == "cd_sigma_nm":
            before = float(baseline_yield.get("cd_sigma_nm", np.nan))
            after = float(mc_after.get("cd_sigma_nm", np.nan))
        else:
            before = float(metrics_base.get(key, np.nan))
            after = float(metrics_opt.get(key, np.nan))
        delta = after - before
        pct = 100.0 * delta / abs(before) if before not in (0.0,) and np.isfinite(before) else float("nan")
        deltas[key] = {
            "before": before,
            "after": after,
            "delta": delta,
            "delta_pct": pct,
        }
    return {
        "pattern": pattern_name,
        "target_cd_nm": target,
        "setpoint": {
            "dose": float(stage1["dose"]),
            "focus_nm": float(stage1["focus_nm"]),
        },
        "mask": {
            "bias_nm": float(stage2["bias_nm"]),
            "sraf_width_nm": float(stage2["sraf_width_nm"]),
            "sraf_offset_nm": float(stage2["sraf_offset_nm"]),
            "threshold": threshold_used,
            "threshold_recalibration_error_nm": calibration_error,
            "surrogate_threshold": float(model.resist.threshold),
            "surrogate_cd_offset_nm": float(model.cd_offset),
        },
        "stage1_setpoint": stage1,
        "stage2_mask": stage2,
        "baseline": {
            "window": metrics_base,
            "yield": baseline_yield,
        },
        "optimized": {
            "window": metrics_opt,
            "yield": mc_after,
        },
        "deltas": deltas,
        "fem_optimized_file": fem_opt_file,
        "fem_optimized_file_meta": {
            "n_doses": int(fem_opt.doses.size),
            "n_focus": int(fem_opt.focus.size),
            "mask_cd_offsets": list(map(float, fem_opt.mask_cd_offsets)) if fem_opt.mask_cd_offsets is not None else [],
        },
        "runtime_s": float(time.perf_counter() - t_all),
    }

