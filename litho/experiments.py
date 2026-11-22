"""Reusable experiment helpers: calibration lookup, FEM construction, reports."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence

import numpy as np

from .calibrate import calibrate_threshold
from .config import LithoConfig, ProcessConfig, ResistConfig
from .masks import Mask, with_bias
from .patterns import get_pattern
from .utils import jsonable, read_json
from .window import FEM, focus_exposure_matrix, window_summary


def resolve_threshold(
    pattern_name: str,
    config: LithoConfig,
    calibration_path: str | Path = "results/calibration.json",
    *,
    allow_calibrate: bool = True,
) -> tuple[float, str]:
    """Return (threshold, source) from a calibration file or fresh calibration."""
    path = Path(calibration_path)
    if path.exists():
        data = read_json(path)
        entry = data.get("patterns", {}).get(pattern_name)
        if entry and entry.get("threshold") is not None:
            return float(entry["threshold"]), f"calibration:{path}"
    if not allow_calibrate:
        return float(config.resist.threshold), "config (uncalibrated)"
    spec = get_pattern(pattern_name)
    mask = spec.build()
    cal = calibrate_threshold(
        mask, config.optical, config.resist, spec.target_cd_nm,
        dose=config.resist.dose_nominal, focus_nm=0.0,
    )
    return float(cal["threshold"]), "on-the-fly calibration"


def resist_for(pattern_name: str, config: LithoConfig,
               calibration_path: str | Path = "results/calibration.json") -> tuple[ResistConfig, str, float]:
    threshold, source = resolve_threshold(pattern_name, config, calibration_path)
    resist = ResistConfig.from_dict(config.resist.to_dict())
    resist.threshold = threshold
    return resist, source, threshold


FEM_FILENAMES = {
    "dense_45nm": "fem_dense45.npz",
    "semi_isolated_50nm": "fem_semi_isolated_50nm.npz",
    "contact_60nm": "fem_contact_60nm.npz",
}

YIELD_FILENAMES = {
    "dense_45nm": "yield_dense45.json",
    "semi_isolated_50nm": "yield_semi_isolated_50nm.json",
    "contact_60nm": "yield_contact_60nm.json",
}


def fem_filename(pattern_name: str) -> str:
    return FEM_FILENAMES.get(pattern_name, f"fem_{pattern_name}.npz")


def yield_filename(pattern_name: str) -> str:
    return YIELD_FILENAMES.get(pattern_name, f"yield_{pattern_name}.json")


def opt_fem_filename(pattern_name: str) -> str:
    base = fem_filename(pattern_name)
    if base.startswith("fem_"):
        return "fem_opt_" + base[4:]
    return "fem_opt_" + base


def _attach_mask_cd_table(
    fem: FEM,
    mask: Mask,
    config: LithoConfig,
    resist: ResistConfig,
    doses: Sequence[float],
    focus: Sequence[float],
    offsets: Sequence[float],
    *,
    n_jobs: int = 1,
    model: str = "develop",
    base_meta: Dict[str, Any] | None = None,
) -> FEM:
    offsets = sorted({float(o) for o in offsets} | {0.0})
    cd_tab = []
    status_tab = []
    for off in offsets:
        if abs(off) < 1e-12:
            cd_tab.append(fem.cd)
            status_tab.append(fem.status)
            continue
        m2 = with_bias(mask, off)
        f2 = focus_exposure_matrix(
            m2,
            config.optical,
            resist,
            doses,
            focus,
            n_jobs=n_jobs,
            model=model,
            meta=dict(base_meta or {}),
        )
        cd_tab.append(f2.cd)
        status_tab.append(f2.status)
    fem.mask_cd_offsets = np.asarray(offsets, dtype=float)
    fem.cd_mask = np.stack(cd_tab)
    fem.status_mask = np.stack(status_tab)
    fem.meta["mask_cd_offsets"] = list(map(float, offsets))
    return fem


def build_fem_from_mask(
    mask: Mask,
    config: LithoConfig,
    resist: ResistConfig,
    doses: Sequence[float],
    focus: Sequence[float],
    *,
    meta: Dict[str, Any] | None = None,
    mask_cd_offsets: Sequence[float] | None = (-3.0, 0.0, 3.0),
    n_jobs: int = 1,
    model: str = "develop",
) -> FEM:
    """Build a FEM (and optional 3-D mask-CD table) from an arbitrary mask."""
    base_meta = dict(meta or {})
    base_meta.setdefault("grid_nm", mask.meta.get("grid_nm", 1.0))
    base_meta.setdefault("pitch_nm", mask.meta.get("pitch_nm"))
    base_meta.setdefault("feature_type", mask.meta.get("feature_type"))
    base_meta.setdefault("mask_meta", mask.meta)
    base_meta.setdefault("optical", config.optical.to_dict())
    base_meta.setdefault("resist", resist.to_dict())
    fem = focus_exposure_matrix(
        mask,
        config.optical,
        resist,
        doses,
        focus,
        n_jobs=n_jobs,
        model=model,
        meta=base_meta,
    )
    if mask_cd_offsets:
        _attach_mask_cd_table(
            fem,
            mask,
            config,
            resist,
            doses,
            focus,
            mask_cd_offsets,
            n_jobs=n_jobs,
            model=model,
            base_meta=base_meta,
        )
    return fem


def build_fem(
    pattern_name: str,
    config: LithoConfig,
    doses: Sequence[float],
    focus: Sequence[float],
    *,
    threshold: float | None = None,
    calibration_path: str | Path = "results/calibration.json",
    process: ProcessConfig | None = None,
    n_jobs: int = 1,
    model: str = "develop",
    psm: str | None = None,
    mask_cd_offsets: Sequence[float] | None = (-3.0, 0.0, 3.0),
) -> FEM:
    spec = get_pattern(pattern_name)
    mask = spec.build(**({"psm": psm} if psm else {}))
    resist, source, th = resist_for(pattern_name, config, calibration_path)
    if threshold is not None:
        resist.threshold = float(threshold)
        th = float(threshold)
        source = "explicit"
    proc = process or config.process
    base_meta = {
        "pattern": pattern_name,
        "target_cd_nm": spec.target_cd_nm,
        "cd_tolerance_pct": spec.cd_tolerance_pct,
        "nominal_dose": 1.0,
        "nominal_focus_nm": 0.0,
        "calibrated_threshold": th,
        "threshold_source": source,
        "process": proc.to_dict(),
        "builder": spec.builder,
        "builder_kwargs": spec.builder_kwargs,
    }
    fem = focus_exposure_matrix(
        mask,
        config.optical,
        resist,
        doses,
        focus,
        n_jobs=n_jobs,
        model=model,
        meta=base_meta,
    )
    if mask_cd_offsets:
        _attach_mask_cd_table(
            fem,
            mask,
            config,
            resist,
            doses,
            focus,
            mask_cd_offsets,
            n_jobs=n_jobs,
            model=model,
            base_meta=base_meta,
        )
    return fem


def fem_metrics(fem: FEM, *, compute_ellipse: bool = True) -> Dict[str, Any]:
    proc = ProcessConfig.from_dict(fem.meta.get("process", {}))
    w = window_summary(
        fem,
        el_target=proc.el_target_pct,
        dof_target=proc.dof_target_nm,
        compute_ellipse=compute_ellipse,
    )
    rect = w["rectangle"]
    ell = w["ellipse"]
    return {
        "pattern": fem.meta.get("pattern", "unknown"),
        "target_cd_nm": w["target_cd_nm"],
        "cd_tolerance_pct": w["cd_tolerance_pct"],
        "calibrated_threshold": fem.meta.get("calibrated_threshold"),
        "threshold_source": fem.meta.get("threshold_source"),
        "dof_at_5pct_el_nm": w["dof_at_el_target_nm"],
        "el_at_100nm_dof_pct": w["el_at_dof_target_pct"],
        "rect_dof_nm": rect.get("dof_nm"),
        "rect_el_pct": rect.get("el_pct"),
        "rect_area_pct_nm": rect.get("area"),
        "rect_center_dose": rect.get("center_dose"),
        "rect_center_focus_nm": rect.get("center_focus_nm"),
        "ellipse_area_pct_nm": ell.get("area"),
        "ellipse_el_pct": ell.get("el_pct"),
        "ellipse_dof_nm": ell.get("dof_nm"),
        "ellipse_center_dose": ell.get("center_dose"),
        "ellipse_center_focus_nm": ell.get("center_focus_nm"),
        "meef": w["meef"].get("meef"),
        "meef_status": w["meef"].get("status"),
        "nils_center": w["nils_at_nominal"],
        "spec_fraction": w["spec_fraction"],
        "n_doses": int(fem.doses.size),
        "n_focus": int(fem.focus.size),
        "fem_samples": int(fem.doses.size * fem.focus.size),
        "fem_runtime_s": fem.meta.get("runtime_s"),
        "model": fem.meta.get("model"),
        "el_dof": w["el_dof"],
        "spec_mask": w["spec_mask"],
        "rectangle": rect,
        "ellipse": ell,
    }


CSV_COLUMNS = [
    "pattern",
    "target_cd_nm",
    "cd_tolerance_pct",
    "calibrated_threshold",
    "dof_at_5pct_el_nm",
    "el_at_100nm_dof_pct",
    "rect_dof_nm",
    "rect_el_pct",
    "rect_area_pct_nm",
    "rect_center_dose",
    "rect_center_focus_nm",
    "ellipse_area_pct_nm",
    "ellipse_el_pct",
    "ellipse_dof_nm",
    "ellipse_center_dose",
    "ellipse_center_focus_nm",
    "meef",
    "nils_center",
    "spec_fraction",
    "n_doses",
    "n_focus",
    "fem_samples",
    "fem_runtime_s",
    "model",
]


def write_process_windows_csv(rows: Iterable[Dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: jsonable(r.get(k)) for k in CSV_COLUMNS})


def metrics_for_json(metrics: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in metrics.items():
        if k == "spec_mask":
            out[k] = v.astype(int).tolist() if isinstance(v, np.ndarray) else v
        elif k == "el_dof":
            out[k] = {kk: jsonable(vv) for kk, vv in v.items()}
        else:
            out[k] = jsonable(v)
    return out
