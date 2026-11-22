"""Figure generation for LithoProcessWindow (PNG, 150 dpi)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Ellipse, Rectangle  # noqa: E402

from .config import OpticalConfig, ResistConfig  # noqa: E402
from .imaging import abbe_image, image_contrast  # noqa: E402
from .masks import Mask  # noqa: E402
from .window import FEM, window_summary  # noqa: E402

DPI = 150
STYLE = {
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "figure.autolayout": True,
}


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def _central_slice(mask: Mask, half_nm: float = 180.0):
    meta = mask.meta
    grid = float(meta.get("grid_nm", 1.0))
    if mask.transmission.ndim == 1:
        n = mask.transmission.size
        x = (np.arange(n) - n // 2) * grid
        sel = np.abs(x) <= half_nm
        return x[sel], sel
    n = mask.transmission.shape[1]
    x = (np.arange(n) - n // 2) * grid
    sel = np.abs(x) <= half_nm
    return x[sel], sel


def plot_aerial_vs_defocus(
    mask: Mask,
    optical: OpticalConfig,
    path: Path,
    defocus_values: Sequence[float] = (0.0, 40.0, 80.0),
    half_nm: float = 180.0,
) -> Path:
    x, sel = _central_slice(mask, half_nm)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for z in defocus_values:
        img = abbe_image(mask, optical, z)
        if img.ndim == 2:
            img = img[img.shape[0] // 2]
        c = image_contrast(img, mask.meta)
        ax.plot(x, img[sel], lw=1.3, label=f"focus {z:g} nm (contrast {c:.3f})")
    ax.set_xlabel("Position (nm)")
    ax.set_ylabel("Aerial image intensity (normalised)")
    ax.set_title(f"Aerial image vs defocus: {mask.meta.get('feature_type')} CD "
                 f"{mask.meta.get('cd_nm'):g} nm")
    ax.legend(loc="best")
    _save(fig, path)
    return path


def plot_resist_profile(
    mask: Mask,
    optical: OpticalConfig,
    resist: ResistConfig,
    path: Path,
    half_nm: float = 150.0,
) -> Path:
    import litho

    sim = litho.simulate(mask, optical, resist, dose=1.0, defocus_nm=0.0)
    prof = sim["profile"]
    if prof.ndim == 2:
        prof = prof[prof.shape[0] // 2]
    x, sel = _central_slice(mask, half_nm)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(x, prof[sel], lw=1.6, color="tab:blue", label="remaining resist")
    ax.axhline(0.5, color="0.4", ls="--", lw=0.9, label="50% edge level")
    for e in (sim["left_edge_nm"], sim["right_edge_nm"]):
        if e is not None and np.isfinite(e):
            ax.axvline(e, color="tab:red", ls=":", lw=0.9)
    ax.set_xlabel("Position (nm)")
    ax.set_ylabel("Remaining resist fraction")
    ax.set_title(
        f"Developed resist and CD metrology: CD = {sim['cd_nm']:.2f} nm "
        f"(target {mask.meta.get('target_cd_nm'):g} nm)"
    )
    ax.legend(loc="best")
    _save(fig, path)
    return path


def plot_bossung(
    fem: FEM,
    path: Path,
    *,
    target_cd_nm: float | None = None,
    cd_tolerance_pct: float | None = None,
) -> Path:
    target = target_cd_nm or fem.target_cd_nm
    tol = cd_tolerance_pct or fem.meta.get("cd_tolerance_pct", 10.0)
    band = target * tol / 100.0
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.axhspan(target - band, target + band, color="tab:green", alpha=0.12,
               label=f"CD spec ±{tol:g}%")
    cmap = plt.get_cmap("viridis")
    nd = fem.doses.size
    for i in range(nd):
        y = fem.cd[i]
        if np.isfinite(y).sum() < 2:
            continue
        color = cmap(i / max(nd - 1, 1))
        ax.plot(fem.focus, y, color=color, lw=1.0, alpha=0.85)
        if i in (0, nd // 2, nd - 1):
            ax.annotate(f"{fem.doses[i]:.2f}x", (fem.focus[-1], y[-1]),
                        xytext=(3, 0), textcoords="offset points",
                        fontsize=7, color=color)
    ax.set_xlabel("Defocus (nm)")
    ax.set_ylabel("Measured CD (nm)")
    ax.set_title(
        f"Bossung curves, {fem.meta.get('pattern', '')} "
        f"({fem.doses.size} doses, {fem.focus.size} focus points)"
    )
    ax.legend(loc="upper center")
    _save(fig, path)
    return path


def plot_process_window(
    fem: FEM,
    path: Path,
    *,
    target_cd_nm: float | None = None,
    cd_tolerance_pct: float | None = None,
) -> Path:
    target = target_cd_nm or fem.target_cd_nm
    tol = cd_tolerance_pct or fem.meta.get("cd_tolerance_pct", 10.0)
    w = window_summary(fem, target_cd_nm=target, cd_tolerance_pct=tol)
    spec = w["spec_mask"]
    rect = w["rectangle"]
    ell = w["ellipse"]
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    cd = fem.cd.T
    im = ax.pcolormesh(fem.doses, fem.focus, cd, shading="auto", cmap="magma")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("Measured CD (nm)")
    ax.contour(fem.doses, fem.focus, spec.T.astype(float), levels=[0.5],
               colors="white", linewidths=1.4, linestyles="--")
    if np.isfinite(rect.get("center_dose", np.nan)):
        d_lo, d_hi = rect["dose_range"]
        f_lo, f_hi = rect["focus_range"]
        ax.add_patch(Rectangle((d_lo, f_lo), d_hi - d_lo, f_hi - f_lo,
                               fill=False, edgecolor="cyan", lw=1.8,
                               label=f"max rectangle {rect['el_pct']:.2f}% x "
                                     f"{rect['dof_nm']:.0f} nm"))
    if np.isfinite(ell.get("center_dose", np.nan)):
        ad = ell["center_dose"] * ell["el_pct"] / 200.0
        af = ell["dof_nm"] / 2.0
        ax.add_patch(Ellipse((ell["center_dose"], ell["center_focus_nm"]),
                             2 * ad, 2 * af, fill=False, edgecolor="lime",
                             lw=1.6, label=f"max ellipse area {ell['area']:.0f}"))
    ax.set_xlabel("Relative dose (nominal = 1.0)")
    ax.set_ylabel("Defocus (nm)")
    ax.set_title(f"Process window: {fem.meta.get('pattern', '')} "
                 f"(CD {target:g} ± {tol:g}%)")
    ax.legend(loc="lower right", framealpha=0.85)
    _save(fig, path)
    return path


def plot_el_dof(
    metrics_by_pattern: Dict[str, Dict[str, Any]],
    path: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for name, m in metrics_by_pattern.items():
        curve = m.get("el_dof")
        if not curve:
            continue
        el = np.asarray(curve["el_pct"], dtype=float)
        dof = np.asarray(curve["dof_nm"], dtype=float)
        ok = np.isfinite(dof)
        ax.plot(el[ok], dof[ok], marker="o", ms=2.5, lw=1.2,
                label=f"{name} (target {m.get('target_cd_nm'):g} nm)")
    ax.set_xlabel("Exposure latitude (%)")
    ax.set_ylabel("Usable depth of focus (nm)")
    ax.set_title("EL-DOF trade-off curves (max rectangle at each EL)")
    ax.legend(loc="best")
    _save(fig, path)
    return path


def plot_yield_histogram(
    samples_nm: np.ndarray,
    path: Path,
    *,
    target_cd_nm: float,
    cd_tolerance_pct: float,
    yield_value: float,
    pattern: str = "",
) -> Path:
    band = target_cd_nm * cd_tolerance_pct / 100.0
    x = np.asarray(samples_nm, dtype=float)
    x = x[np.isfinite(x)]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.hist(x, bins=60, color="tab:blue", alpha=0.75, edgecolor="white")
    ax.axvline(target_cd_nm - band, color="tab:red", ls="--", lw=1.1)
    ax.axvline(target_cd_nm + band, color="tab:red", ls="--", lw=1.1,
               label=f"spec {target_cd_nm - band:.1f}..{target_cd_nm + band:.1f} nm")
    ax.axvline(target_cd_nm, color="k", ls=":", lw=0.9)
    ax.set_xlabel("Simulated CD (nm)")
    ax.set_ylabel("Sample count")
    ax.set_title(f"Monte-Carlo CD distribution, {pattern}: yield {yield_value * 100:.3f}%")
    ax.legend(loc="best")
    _save(fig, path)
    return path


def plot_sobol(
    sensitivity_by_pattern: Dict[str, Dict[str, Any]],
    path: Path,
) -> Path:
    sources = ["dose", "focus", "mask_cd", "resist_threshold"]
    names = list(sensitivity_by_pattern)
    x = np.arange(len(sources))
    width = 0.8 / max(len(names), 1)
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    for k, name in enumerate(names):
        s = sensitivity_by_pattern[name].get("sobol_first_order", {})
        vals = [s.get(src, 0.0) for src in sources]
        ax.bar(x + (k - 0.5 * (len(names) - 1)) * width, vals, width,
               label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(["dose", "focus", "mask CD", "resist threshold"])
    ax.set_ylabel("First-order Sobol index (CD variance)")
    ax.set_title("Variance contribution of process-noise sources")
    ax.legend(loc="best")
    _save(fig, path)
    return path


def plot_optimization(
    report: Dict[str, Any],
    baseline_fem: FEM,
    optimized_fem: FEM,
    path: Path,
    *,
    pattern: str = "dense_45nm",
) -> Path:
    p = report.get("patterns", {}).get(pattern, {})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.1))
    for label, key in (("setpoint", "stage1_setpoint"), ("mask", "stage2_mask")):
        hist = p.get(key, {}).get("history", [])
        if hist:
            ax1.plot([h["iteration"] for h in hist], [h["loss"] for h in hist],
                     lw=1.2, label=f"{label} Adam")
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Objective value")
    ax1.set_title(f"Optimizer convergence, {pattern}")
    ax1.legend(loc="best")

    for fem, label, color in ((baseline_fem, "baseline", "tab:blue"),
                              (optimized_fem, "optimized", "tab:orange")):
        w = window_summary(fem)
        spec = w["spec_mask"].T.astype(float)
        ax2.contour(fem.doses, fem.focus, spec, levels=[0.5], colors=color,
                    linewidths=1.5)
        rect = w["rectangle"]
        if np.isfinite(rect.get("center_dose", np.nan)):
            d_lo, d_hi = rect["dose_range"]
            f_lo, f_hi = rect["focus_range"]
            ax2.add_patch(Rectangle((d_lo, f_lo), d_hi - d_lo, f_hi - f_lo,
                                    fill=False, edgecolor=color, lw=1.0, ls="--"))
        ax2.plot([], [], color=color,
                 label=f"{label}: DOF@5%={w['dof_at_el_target_nm']:.0f} nm, "
                       f"area={w['rectangle']['area']:.0f}")
    ax2.set_xlabel("Relative dose")
    ax2.set_ylabel("Defocus (nm)")
    ax2.set_title("Process-window comparison (spec contour)")
    ax2.legend(loc="best")
    _save(fig, path)
    return path


def make_all_figures(
    figure_dir: str | Path,
    *,
    dense_mask: Mask,
    optical: OpticalConfig,
    resist: ResistConfig,
    fems: Dict[str, FEM],
    metrics: Dict[str, Dict[str, Any]],
    yields: Dict[str, Dict[str, Any]],
    sensitivity: Dict[str, Dict[str, Any]],
    optimization_report: Dict[str, Any],
    yield_samples: np.ndarray | None = None,
) -> Dict[str, str]:
    """Generate every figure requested by the project."""
    figdir = Path(figure_dir)
    figdir.mkdir(parents=True, exist_ok=True)
    out: Dict[str, str] = {}
    out["aerial_vs_defocus"] = str(plot_aerial_vs_defocus(
        dense_mask, optical, figdir / "aerial_vs_defocus.png"))
    out["resist_profile_cd"] = str(plot_resist_profile(
        dense_mask, optical, resist, figdir / "resist_profile_cd.png"))
    dense_fem = fems["dense_45nm"]
    out["bossung_dense"] = str(plot_bossung(
        dense_fem, figdir / "bossung_dense.png"))
    out["process_window_dense"] = str(plot_process_window(
        dense_fem, figdir / "process_window_dense.png"))
    out["el_dof_curves"] = str(plot_el_dof(
        metrics, figdir / "el_dof_curves.png"))
    if yield_samples is not None:
        out["yield_histogram"] = str(plot_yield_histogram(
            yield_samples, figdir / "yield_histogram_dense.png",
            target_cd_nm=45.0, cd_tolerance_pct=10.0,
            yield_value=yields["dense_45nm"]["yield"], pattern="dense_45nm"))
    out["sobol"] = str(plot_sobol(sensitivity, figdir / "sobol_contributions.png"))
    opt_fem_path = optimization_report.get("patterns", {}).get(
        "dense_45nm", {}).get("fem_optimized_file")
    if opt_fem_path and Path(opt_fem_path).exists():
        opt_fem = FEM.load(opt_fem_path)
        out["optimization"] = str(plot_optimization(
            optimization_report, dense_fem, opt_fem,
            figdir / "optimizer_convergence.png"))
    return out
