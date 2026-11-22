"""Named layout definitions used by the CLI, pipeline and tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict

from .masks import Mask, contact_array, isolated_line, line_space


@dataclass(frozen=True)
class PatternSpec:
    name: str
    feature_type: str
    target_cd_nm: float
    cd_tolerance_pct: float
    builder: str
    builder_kwargs: Dict[str, Any] = field(default_factory=dict)
    bias_range_nm: tuple[float, float] = (-6.0, 6.0)
    sraf_width_range_nm: tuple[float, float] | None = None
    sraf_offset_range_nm: tuple[float, float] | None = None
    psm: str = "binary"

    def build(self, **overrides: Any) -> Mask:
        kw = dict(self.builder_kwargs)
        kw.update(overrides)
        if self.builder == "line_space":
            m = line_space(**kw, psm=self.psm, target_cd_nm=self.target_cd_nm)
        elif self.builder == "isolated_line":
            m = isolated_line(**kw, psm=self.psm, target_cd_nm=self.target_cd_nm)
        elif self.builder == "contact_array":
            m = contact_array(**kw, psm=self.psm, target_cd_nm=self.target_cd_nm)
        else:
            raise ValueError(f"unknown builder {self.builder}")
        meta = dict(m.meta)
        meta["pattern"] = self.name
        return Mask(m.transmission, meta)


PATTERNS: Dict[str, PatternSpec] = {
    "dense_45nm": PatternSpec(
        name="dense_45nm",
        feature_type="line_space",
        target_cd_nm=45.0,
        cd_tolerance_pct=10.0,
        builder="line_space",
        builder_kwargs=dict(pitch_nm=88.0, cd_nm=45.0, grid_nm=1.0, n_periods=8),
        bias_range_nm=(-5.0, 5.0),
        sraf_width_range_nm=(0.0, 14.0),
        sraf_offset_range_nm=(2.0, 10.0),
    ),
    "semi_isolated_50nm": PatternSpec(
        name="semi_isolated_50nm",
        feature_type="isolated_line",
        target_cd_nm=50.0,
        cd_tolerance_pct=10.0,
        builder="isolated_line",
        builder_kwargs=dict(cd_nm=50.0, field_nm=1280.0, grid_nm=1.0),
        bias_range_nm=(-8.0, 8.0),
        sraf_width_range_nm=(0.0, 28.0),
        sraf_offset_range_nm=(25.0, 90.0),
    ),
    "contact_60nm": PatternSpec(
        name="contact_60nm",
        feature_type="contact_array",
        target_cd_nm=60.0,
        cd_tolerance_pct=10.0,
        builder="contact_array",
        builder_kwargs=dict(
            cd_nm=60.0, pitch_nm=120.0, grid_nm=1.0, n_periods=4,
            tone="dark_field",
        ),
        bias_range_nm=(-8.0, 8.0),
        sraf_width_range_nm=None,
        sraf_offset_range_nm=None,
    ),
}

DEFAULT_PATTERNS = tuple(PATTERNS.keys())


def get_pattern(name: str) -> PatternSpec:
    if name not in PATTERNS:
        raise KeyError(f"unknown pattern {name!r}; choose from {sorted(PATTERNS)}")
    return PATTERNS[name]


def build_pattern(name: str, **overrides: Any) -> Mask:
    return get_pattern(name).build(**overrides)
