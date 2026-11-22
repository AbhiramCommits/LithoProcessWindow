"""Configuration objects and YAML helpers for LithoProcessWindow.

The optical model is scalar (thin-mask, Kirchhoff) partially coherent imaging.
All lengths are nanometres, spatial frequencies are cycles/nm.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml


@dataclass
class OpticalConfig:
    """Scalar partially-coherent projection optics.

    Parameters
    ----------
    wavelength_nm : float
        Vacuum wavelength.
    NA : float
        Image-side numerical aperture.
    sigma_inner, sigma_outer : float
        Annular illumination inner/outer partial coherence factors
        (source radius normalised to NA).
    immersion_index : float
        Refractive index at the wafer (1.44 for ArF water immersion, 1.0 for dry/EUV).
    polarization : bool
        Recorded flag only: this build uses a scalar (polarisation-independent) model.
    n_source_radial, n_source_angular : int
        Abbe source discretisation.
    defocus_model : {"exact", "fresnel"}
        "exact" uses the spherical phase
        ``exp(+i 2*pi/lambda * z * (n - sqrt(n^2 - (lambda*f)^2)))``;
        "fresnel" uses its quadratic expansion ``exp(+i*pi*lambda*z*f^2/n)``.
    """

    wavelength_nm: float = 193.0
    NA: float = 1.35
    sigma_inner: float = 0.6
    sigma_outer: float = 0.9
    immersion_index: float = 1.44
    polarization: bool = False
    n_source_radial: int = 4
    n_source_angular: int = 12
    defocus_model: str = "exact"

    def __post_init__(self) -> None:
        if self.wavelength_nm <= 0:
            raise ValueError("wavelength_nm must be positive")
        if not (0 < self.NA < self.immersion_index):
            raise ValueError("require 0 < NA < immersion_index for propagating pupil")
        if not (0.0 <= self.sigma_inner < self.sigma_outer <= 1.0):
            raise ValueError("require 0 <= sigma_inner < sigma_outer <= 1")
        if self.defocus_model not in ("exact", "fresnel"):
            raise ValueError("defocus_model must be 'exact' or 'fresnel'")

    @property
    def k_max(self) -> float:
        """Pupil cutoff spatial frequency in cycles/nm (NA/lambda)."""
        return self.NA / self.wavelength_nm

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OpticalConfig":
        allowed = {f.name for f in fields(cls)}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"unknown optical keys: {sorted(unknown)}")
        return cls(**data)


@dataclass
class ResistConfig:
    """Phenomenological positive-tone resist.

    The normalised *development extent* is

        D = 1 / (1 + (I * dose / threshold) ** (-n))

    (the expression requested by the project brief).  The remaining-resist
    fraction used for metrology is ``R = 1 - D = 1/(1 + (I*dose/threshold)**n)``.
    A Gaussian acid-diffusion blur is applied to the optical intensity before
    the resist contrast curve.

    ``dill_A/B/C`` are accepted for bookkeeping; the Dill exposure kinetics are
    not used by the scalar resist model in this build.
    """

    threshold: float = 0.30
    contrast_n: float = 12.0
    dose_nominal: float = 1.0
    dill_A: Optional[float] = None
    dill_B: Optional[float] = None
    dill_C: Optional[float] = None
    acid_diffusion_sigma_nm: float = 4.0

    def __post_init__(self) -> None:
        if self.threshold <= 0:
            raise ValueError("threshold must be positive")
        if self.contrast_n <= 0:
            raise ValueError("contrast_n must be positive")
        if self.dose_nominal <= 0:
            raise ValueError("dose_nominal must be positive")
        if self.acid_diffusion_sigma_nm < 0:
            raise ValueError("acid_diffusion_sigma_nm must be non-negative")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ResistConfig":
        allowed = {f.name for f in fields(cls)}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"unknown resist keys: {sorted(unknown)}")
        return cls(**data)


@dataclass
class ProcessConfig:
    """CD specification and Monte-Carlo process-noise budget.

    All ``*_3sigma`` entries are *three-sigma* quantities, as is conventional
    for process-control specifications.  The Monte-Carlo sampler converts them
    to standard deviations internally.
    """

    target_cd_nm: Optional[float] = None
    cd_tolerance_pct: float = 10.0
    el_target_pct: float = 5.0
    dof_target_nm: float = 100.0

    dose_3sigma_pct: float = 3.0
    focus_3sigma_nm: float = 45.0
    mask_cd_3sigma_nm: float = 1.5
    threshold_3sigma_pct: float = 2.0

    topography_nm: float = 10.0
    tilt_nm_per_mm: float = 2.0
    field_mm: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProcessConfig":
        allowed = {f.name for f in fields(cls)}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"unknown process keys: {sorted(unknown)}")
        return cls(**data)


@dataclass
class OptimConfig:
    """Differentiable-optimiser settings and objective weights."""

    corner_dose_offsets_pct: Tuple[float, ...] = (-6.0, 0.0, 6.0)
    corner_focus_offsets_nm: Tuple[float, ...] = (-60.0, 0.0, 60.0)
    lambda_cd_var: float = 0.25
    lambda_window_area: float = 2.0e-3
    cd_tol_pct: float = 10.0
    softness_nm: float = 0.6
    lr: float = 0.05
    iterations: int = 160
    window_dose_halfwidth_pct: float = 12.0
    window_focus_halfwidth_nm: float = 120.0
    window_grid: int = 9
    seed: int = 2026


@dataclass
class LithoConfig:
    optical: OpticalConfig = field(default_factory=OpticalConfig)
    resist: ResistConfig = field(default_factory=ResistConfig)
    process: ProcessConfig = field(default_factory=ProcessConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "optical": self.optical.to_dict(),
            "resist": self.resist.to_dict(),
            "process": self.process.to_dict(),
            "optim": asdict(self.optim),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LithoConfig":
        data = dict(data or {})
        od = asdict(OptimConfig())
        for k, v in data.get("optim", {}).items():
            if k in ("corner_dose_offsets_pct", "corner_focus_offsets_nm"):
                v = tuple(v)
            od[k] = v
        return cls(
            optical=OpticalConfig.from_dict(data.get("optical", {})),
            resist=ResistConfig.from_dict(data.get("resist", {})),
            process=ProcessConfig.from_dict(data.get("process", {})),
            optim=OptimConfig(**od),
        )

    def save(self, path: str | Path) -> None:
        save_config(path, self)

    @classmethod
    def load(cls, path: str | Path) -> "LithoConfig":
        return load_config(path)


def save_config(path: str | Path, config: LithoConfig) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config.to_dict(), fh, sort_keys=False)


def load_config(path: str | Path) -> LithoConfig:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return LithoConfig.from_dict(data)


def load_optical_resist(path: str | Path) -> Tuple[OpticalConfig, ResistConfig]:
    """Convenience wrapper used by the CLI and scripts."""
    cfg = load_config(path)
    return cfg.optical, cfg.resist
