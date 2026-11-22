"""Monte-Carlo yield, variance-based sensitivity, and process-control budgets.

The CD response is interpolated from a cached FEM with
``scipy.interpolate.RegularGridInterpolator``.  Mask-CD variation is applied
through the local MEEF and resist-threshold drift through the local
``dCD/dln(dose)`` sensitivity; a random 2% subsample is re-simulated with the
full Abbe/resist model to verify those approximations.
"""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any, Dict, Iterable, Sequence

import numpy as np
from scipy.interpolate import NearestNDInterpolator, RegularGridInterpolator
from scipy.stats import norm, qmc

from .config import OpticalConfig, ProcessConfig, ResistConfig
from .masks import with_bias
from .utils import jsonable
from .window import FEM, _simulate_cd, mee_window

STATUS_OK = 0
STATUS_NO_PRINT = 1
STATUS_BRIDGE = 2
STATUS_EDGE = 3
STATUS_MEAS = 4
STATUS_OUT_OF_RANGE = 9
STATUS_UNKNOWN = 8

_STATUS_MAP = {
    "ok": STATUS_OK,
    "no_print": STATUS_NO_PRINT,
    "bridge": STATUS_BRIDGE,
    "edge_clipped": STATUS_EDGE,
    "measurement_error": STATUS_MEAS,
    "no_in_spec_region": STATUS_MEAS,
}

PHI = 0.6180339887498949


def _status_codes(status: np.ndarray) -> np.ndarray:
    codes = np.full(status.shape, STATUS_UNKNOWN, dtype=float)
    for name, code in _STATUS_MAP.items():
        codes[status == name] = code
    return codes


def prepare_context(fem: FEM, *, meef: float | None = None,
                    name: str = "") -> Dict[str, Any]:
    """Build interpolators and local sensitivities for a FEM."""
    doses = np.asarray(fem.doses, dtype=float)
    focus = np.asarray(fem.focus, dtype=float)
    if doses.size < 2 or focus.size < 2:
        raise ValueError("FEM must have at least 2 doses and 2 focus values")
    cd = np.asarray(fem.cd, dtype=float).copy()
    valid = np.isfinite(cd)
    if valid.sum() < 4:
        raise ValueError("not enough finite CD points for interpolation")
    dd, ff = np.meshgrid(doses, focus, indexing="ij")
    pts = np.column_stack([dd.ravel(), ff.ravel()])
    mask_meta = fem.meta.get("mask_meta", {})
    mask_cd_nominal = float(mask_meta.get("cd_nm", fem.meta.get("target_cd_nm", 0.0)))
    use_mask_grid = (
        fem.cd_mask is not None
        and fem.mask_cd_offsets is not None
        and fem.cd_mask.ndim == 3
    )
    if use_mask_grid:
        axis = mask_cd_nominal + np.asarray(fem.mask_cd_offsets, dtype=float)
        order = np.argsort(axis)
        axis = axis[order]
        cd3 = np.asarray(fem.cd_mask, dtype=float)[order].copy()
        if fem.status_mask is not None:
            st3 = np.asarray(fem.status_mask)[order]
        else:
            st3 = np.broadcast_to(np.asarray(fem.status), cd3.shape)
        mm, dd3, ff3 = np.meshgrid(axis, doses, focus, indexing="ij")
        valid3 = np.isfinite(cd3)
        if valid3.sum() < 4:
            raise ValueError("not enough finite CD points in the mask-CD table")
        if not valid3.all():
            nearest3 = NearestNDInterpolator(
                np.column_stack([mm[valid3], dd3[valid3], ff3[valid3]]),
                cd3[valid3],
            )
            cd3[~valid3] = nearest3(
                np.column_stack([mm[~valid3], dd3[~valid3], ff3[~valid3]])
            )
        cd_interp = RegularGridInterpolator(
            (axis, doses, focus), cd3, bounds_error=False, fill_value=np.nan
        )
        status_codes3 = np.stack([_status_codes(s) for s in st3])
        status_interp = RegularGridInterpolator(
            (axis, doses, focus),
            status_codes3,
            method="nearest",
            bounds_error=False,
            fill_value=STATUS_OUT_OF_RANGE,
        )
    else:
        if not valid.all():
            nearest = NearestNDInterpolator(
                pts[valid.ravel()], cd.ravel()[valid.ravel()]
            )
            cd.ravel()[~valid.ravel()] = nearest(pts[~valid.ravel()])
        cd_interp = RegularGridInterpolator(
            (doses, focus), cd, bounds_error=False, fill_value=np.nan
        )
        status_codes = _status_codes(np.asarray(fem.status))
        status_interp = RegularGridInterpolator(
            (doses, focus),
            status_codes,
            method="nearest",
            bounds_error=False,
            fill_value=STATUS_OUT_OF_RANGE,
        )
    target = fem.meta.get("target_cd_nm")
    if target is None:
        raise ValueError("FEM metadata has no target_cd_nm")
    tol_pct = float(fem.meta.get("cd_tolerance_pct", 10.0))
    nominal_dose = float(fem.meta.get("nominal_dose", 1.0))
    nominal_focus = float(fem.meta.get("nominal_focus_nm", 0.0))
    process = ProcessConfig.from_dict(fem.meta.get("process", {}))
    optical = OpticalConfig.from_dict(fem.meta["optical"])
    resist = ResistConfig.from_dict(fem.meta["resist"])
    mask = fem.meta.get("_mask")
    if meef is None:
        if mask is not None:
            mr = mee_window(
                mask, optical, resist, target,
                center_dose=nominal_dose / float(fem.meta.get("nominal_dose", 1.0)),
                center_focus_nm=nominal_focus,
                model=fem.meta.get("model", "develop"),
            )
            meef = float(mr.get("meef", np.nan))
        else:
            meef = float("nan")
    h = 0.005
    if use_mask_grid:
        p_plus = [[mask_cd_nominal, nominal_dose * (1 + h), nominal_focus]]
        p_minus = [[mask_cd_nominal, nominal_dose * (1 - h), nominal_focus]]
    else:
        p_plus = [[nominal_dose * (1 + h), nominal_focus]]
        p_minus = [[nominal_dose * (1 - h), nominal_focus]]
    cd_plus = float(cd_interp(p_plus)[0])
    cd_minus = float(cd_interp(p_minus)[0])
    if np.isfinite(cd_plus) and np.isfinite(cd_minus):
        dose_sens = (cd_plus - cd_minus) / (np.log(1 + h) - np.log(1 - h))
    else:
        dose_sens = float("nan")
    return {
        "name": name or fem.meta.get("pattern", ""),
        "fem": fem,
        "doses": doses,
        "focus": focus,
        "cd_interp": cd_interp,
        "status_interp": status_interp,
        "cd_filled": cd,
        "use_mask_grid": use_mask_grid,
        "mask_cd_axis": (
            mask_cd_nominal + np.sort(np.asarray(fem.mask_cd_offsets, dtype=float))
            if use_mask_grid
            else None
        ),
        "target_cd_nm": float(target),
        "tol_pct": tol_pct,
        "tol_nm": abs(float(target) * tol_pct / 100.0),
        "mask_cd_nominal": mask_cd_nominal,
        "nominal_dose": nominal_dose,
        "nominal_focus_nm": nominal_focus,
        "process": process,
        "optical": optical,
        "resist": resist,
        "mask": mask,
        "meef": float(meef) if meef is not None else float("nan"),
        "dose_sensitivity_nm_per_ln_dose": float(dose_sens),
        "model": fem.meta.get("model", "develop"),
    }


def _physical_from_unit(
    u: np.ndarray,
    ctx: Dict[str, Any],
    sigmas: Dict[str, float],
    nominal_dose: float | None = None,
    nominal_focus_nm: float | None = None,
) -> Dict[str, np.ndarray]:
    """Map [0,1]^5 unit inputs to physical process variables."""
    u = np.atleast_2d(np.asarray(u, dtype=float))
    nd = u.shape[1]
    z = norm.ppf(np.clip(u[:, :4], 1e-9, 1.0 - 1e-9))
    if nd >= 5:
        field_pos = (u[:, 4] - 0.5) * ctx["process"].field_mm
    else:
        field_pos = np.zeros(u.shape[0])
    dose0 = ctx["nominal_dose"] if nominal_dose is None else float(nominal_dose)
    focus0 = ctx["nominal_focus_nm"] if nominal_focus_nm is None else float(nominal_focus_nm)
    sigma_dose = float(sigmas.get("dose_pct", 0.0)) / 3.0 / 100.0
    sigma_focus = float(sigmas.get("focus_nm", 0.0)) / 3.0
    sigma_mask = float(sigmas.get("mask_cd_nm", 0.0)) / 3.0
    sigma_th = float(sigmas.get("threshold_pct", 0.0)) / 3.0 / 100.0
    topo = float(sigmas.get("topography_nm", ctx["process"].topography_nm))
    tilt = float(sigmas.get("tilt_nm_per_mm", ctx["process"].tilt_nm_per_mm))
    dose = dose0 * (1.0 + z[:, 0] * sigma_dose)
    focus = focus0 + z[:, 1] * sigma_focus + topo + tilt * field_pos
    mask_cd = ctx["mask_cd_nominal"] + z[:, 2] * sigma_mask
    threshold_factor = 1.0 + z[:, 3] * sigma_th
    return {
        "dose": dose,
        "focus_nm": focus,
        "mask_cd_nm": mask_cd,
        "threshold_factor": threshold_factor,
        "field_position_mm": field_pos,
    }


def _predict(
    ctx: Dict[str, Any],
    phys: Dict[str, np.ndarray],
    *,
    clip_to_grid: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolated CD and status code for physical samples."""
    dose = np.asarray(phys["dose"], dtype=float)
    focus = np.asarray(phys["focus_nm"], dtype=float)
    mask_cd = np.asarray(phys["mask_cd_nm"], dtype=float)
    d_lo, d_hi = float(ctx["doses"][0]), float(ctx["doses"][-1])
    f_lo, f_hi = float(ctx["focus"][0]), float(ctx["focus"][-1])
    in_range = (dose >= d_lo) & (dose <= d_hi) & (focus >= f_lo) & (focus <= f_hi)
    if ctx.get("use_mask_grid"):
        axis = np.asarray(ctx["mask_cd_axis"], dtype=float)
        in_range &= (mask_cd >= axis[0]) & (mask_cd <= axis[-1])
        d_eval = np.clip(dose, d_lo, d_hi) if clip_to_grid else dose
        f_eval = np.clip(focus, f_lo, f_hi) if clip_to_grid else focus
        m_eval = np.clip(mask_cd, axis[0], axis[-1]) if clip_to_grid else mask_cd
        cd = np.asarray(
            ctx["cd_interp"](np.column_stack([m_eval, d_eval, f_eval])), dtype=float
        )
        status = np.asarray(
            ctx["status_interp"](np.column_stack([m_eval, d_eval, f_eval])),
            dtype=float,
        ).round().astype(int)
        cd = cd - ctx["dose_sensitivity_nm_per_ln_dose"] * np.log(
            np.asarray(phys["threshold_factor"], dtype=float)
        )
    else:
        d_eval = np.clip(dose, d_lo, d_hi) if clip_to_grid else dose
        f_eval = np.clip(focus, f_lo, f_hi) if clip_to_grid else focus
        cd = np.asarray(ctx["cd_interp"](np.column_stack([d_eval, f_eval])), dtype=float)
        status = np.asarray(
            ctx["status_interp"](np.column_stack([d_eval, f_eval])), dtype=float
        ).round().astype(int)
        dmask = mask_cd - ctx["mask_cd_nominal"]
        th = np.asarray(phys["threshold_factor"], dtype=float)
        cd = cd + ctx["meef"] * dmask - ctx["dose_sensitivity_nm_per_ln_dose"] * np.log(th)
    if not clip_to_grid:
        status[~in_range] = STATUS_OUT_OF_RANGE
    else:
        status[~in_range] = STATUS_OK
    return cd, status


def _classify(
    cd: np.ndarray, status: np.ndarray, target: float, tol_nm: float
) -> Dict[str, np.ndarray]:
    low = target - tol_nm
    high = target + tol_nm
    finite = np.isfinite(cd)
    ok_status = status == STATUS_OK
    flags = {
        "no_print": status == STATUS_NO_PRINT,
        "bridge": status == STATUS_BRIDGE,
        "out_of_range": status == STATUS_OUT_OF_RANGE,
        "other": (~ok_status)
        & (status != STATUS_NO_PRINT)
        & (status != STATUS_BRIDGE)
        & (status != STATUS_OUT_OF_RANGE),
        "cd_too_small": ok_status & finite & (cd < low),
        "cd_too_large": ok_status & finite & (cd > high),
        "in_spec": ok_status & finite & (cd >= low) & (cd <= high),
    }
    flags["ok_but_nan_cd"] = ok_status & ~finite
    return flags


def _summarise(
    cd: np.ndarray,
    status: np.ndarray,
    ctx: Dict[str, Any],
    *,
    n_samples: int,
) -> Dict[str, Any]:
    flags = _classify(cd, status, ctx["target_cd_nm"], ctx["tol_nm"])
    y = float(np.mean(flags["in_spec"]))
    losses = {
        "cd_too_small": float(np.mean(flags["cd_too_small"])),
        "cd_too_large": float(np.mean(flags["cd_too_large"])),
        "no_print": float(np.mean(flags["no_print"])),
        "bridge": float(np.mean(flags["bridge"])),
        "out_of_range": float(np.mean(flags["out_of_range"])),
        "other": float(np.mean(flags["other"] | flags["ok_but_nan_cd"])),
    }
    finite = np.isfinite(cd) & (status == STATUS_OK)
    vals = cd[finite]
    if vals.size:
        cd_mean = float(np.mean(vals))
        cd_sigma = float(np.std(vals, ddof=0))
    else:
        cd_mean = cd_sigma = float("nan")
    return {
        "n_samples": int(n_samples),
        "yield": y,
        "yield_loss_total": 1.0 - y,
        "cd_mean_nm": cd_mean,
        "cd_sigma_nm": cd_sigma,
        "cd_3sigma_low_nm": cd_mean - 3 * cd_sigma,
        "cd_3sigma_high_nm": cd_mean + 3 * cd_sigma,
        "cd_3sigma_range_nm": 6 * cd_sigma,
        "n_cd_valid": int(vals.size),
        "failure_fractions": losses,
        "failure_counts": {k: int(round(v * n_samples)) for k, v in losses.items()},
        "target_cd_nm": ctx["target_cd_nm"],
        "cd_spec_nm": [ctx["target_cd_nm"] - ctx["tol_nm"],
                       ctx["target_cd_nm"] + ctx["tol_nm"]],
        "meef": ctx["meef"],
        "dose_sensitivity_nm_per_ln_dose": ctx["dose_sensitivity_nm_per_ln_dose"],
    }


def monte_carlo_yield(
    fem: FEM,
    sigmas: Dict[str, float] | None = None,
    n_samples: int = 100_000,
    *,
    nominal_dose: float | None = None,
    nominal_focus_nm: float | None = None,
    seed: int = 2026,
    verification_fraction: float = 0.02,
    verification_max: int = 2000,
    meef: float | None = None,
    name: str = "",
    return_samples: bool = False,
) -> Dict[str, Any]:
    """Monte-Carlo CD-yield analysis on the interpolated FEM surface."""
    t0 = time.perf_counter()
    ctx = prepare_context(fem, meef=meef, name=name)
    n = int(n_samples)
    if n < 1:
        raise ValueError("n_samples must be positive")
    sigmas = dict(sigmas or {})
    rng = np.random.default_rng(seed)
    u = rng.random((n, 4))
    field = ((np.arange(n) + 0.5) * PHI) % 1.0 - 0.5
    u = np.column_stack([u, field + 0.5])
    phys = _physical_from_unit(u, ctx, sigmas, nominal_dose, nominal_focus_nm)
    cd, status = _predict(ctx, phys)
    summary = _summarise(cd, status, ctx, n_samples=n)
    summary.update(
        {
            "seed": int(seed),
            "sigmas_3sigma": sigmas,
            "nominal_dose": float(ctx["nominal_dose"] if nominal_dose is None else nominal_dose),
            "nominal_focus_nm": float(
                ctx["nominal_focus_nm"] if nominal_focus_nm is None else nominal_focus_nm
            ),
            "pattern": ctx["name"],
            "verification": _verify(
                ctx, phys, cd, rng, verification_fraction, verification_max
            ),
            "runtime_s": float(time.perf_counter() - t0),
        }
    )
    if return_samples:
        ok = np.isfinite(cd) & (status == STATUS_OK)
        summary["cd_samples_nm"] = cd[ok].copy()
    return summary


def _verify(
    ctx: Dict[str, Any],
    phys: Dict[str, np.ndarray],
    predicted: np.ndarray,
    rng: np.random.Generator,
    fraction: float,
    max_verify: int,
) -> Dict[str, Any]:
    n = predicted.size
    n_verify = min(int(round(fraction * n)), int(max_verify), n)
    out: Dict[str, Any] = {
        "requested_fraction": float(fraction),
        "n_requested": int(round(fraction * n)),
        "n_verified": 0,
        "fraction_verified": 0.0,
        "interp_rms_error_nm": float("nan"),
        "interp_max_error_nm": float("nan"),
        "interp_mean_error_nm": float("nan"),
        "status": "not_verified",
    }
    mask = ctx["mask"]
    if n_verify <= 0 or mask is None:
        return out
    idx = rng.choice(n, size=n_verify, replace=False)
    errs = []
    sim_cds = []
    preds = []
    for k in idx:
        dmask = phys["mask_cd_nm"][k] - ctx["mask_cd_nominal"]
        try:
            mb = with_bias(mask, float(dmask))
        except Exception:
            continue
        rc = replace(
            ctx["resist"], threshold=ctx["resist"].threshold * phys["threshold_factor"][k]
        )
        cd_sim = _simulate_cd(
            mb,
            ctx["optical"],
            rc,
            float(phys["dose"][k]),
            float(phys["focus_nm"][k]),
            model=ctx["model"],
        )
        if np.isfinite(cd_sim) and np.isfinite(predicted[k]):
            errs.append(float(predicted[k] - cd_sim))
            sim_cds.append(float(cd_sim))
            preds.append(float(predicted[k]))
    if errs:
        e = np.asarray(errs)
        out.update(
            {
                "n_verified": int(len(errs)),
                "fraction_verified": float(len(errs) / n),
                "interp_rms_error_nm": float(np.sqrt(np.mean(e**2))),
                "interp_max_error_nm": float(np.max(np.abs(e))),
                "interp_mean_error_nm": float(np.mean(e)),
                "interp_bias_nm": float(np.mean(e)),
                "status": "ok",
                "example_predicted_nm": preds[:5],
                "example_simulated_nm": sim_cds[:5],
            }
        )
    else:
        out["status"] = "no_finite_pairs"
    return out


def _sobol_function(ctx: Dict[str, Any], sigmas: Dict[str, float]):
    def f(u: np.ndarray) -> np.ndarray:
        phys = _physical_from_unit(u, ctx, sigmas)
        cd, _ = _predict(ctx, phys, clip_to_grid=True)
        return cd

    return f


def sensitivity(
    fem: FEM,
    sigmas: Dict[str, float] | None = None,
    *,
    n_samples: int = 50_000,
    sobol_n: int = 262_144,
    seed: int = 2026,
    meef: float | None = None,
) -> Dict[str, Any]:
    """One-at-a-time and Saltelli first-order Sobol sensitivity of CD.

    The four random sources are dose, focus, mask CD and resist-threshold
    drift.  A scrambled Sobol set of ``2 * sobol_n`` points is randomly split
    into the A and B matrices of the Saltelli design; this avoids the strong
    block correlation of consecutive Sobol blocks.  The deterministic tilt is
    held at the field centre for the variance decomposition.
    """
    ctx = prepare_context(fem, meef=meef)
    sigmas = dict(sigmas or {})
    sources = ["dose_pct", "focus_nm", "mask_cd_nm", "threshold_pct"]
    labels = {
        "dose_pct": "dose",
        "focus_nm": "focus",
        "mask_cd_nm": "mask_cd",
        "threshold_pct": "resist_threshold",
    }
    rng = np.random.default_rng(seed)
    n = int(n_samples)
    base_u = rng.random((n, 4))
    field = ((np.arange(n) + 0.5) * PHI) % 1.0 - 0.5
    base_u = np.column_stack([base_u, field + 0.5])

    oat = {}
    for src in sources:
        s = {k: 0.0 for k in sources}
        s[src] = float(sigmas.get(src, 0.0))
        phys = _physical_from_unit(base_u, ctx, s)
        cd, _ = _predict(ctx, phys, clip_to_grid=True)
        vals = cd[np.isfinite(cd)]
        oat[src] = {
            "cd_sigma_nm": float(np.std(vals)) if vals.size else 0.0,
            "cd_mean_nm": float(np.mean(vals)) if vals.size else float("nan"),
        }

    d = 4
    m = int(sobol_n)
    if m < 8:
        m = 8
    if m & (m - 1):
        m = 2 ** int(np.ceil(np.log2(m)))
    sob = qmc.Sobol(d=d, scramble=True, seed=seed)
    S = sob.random(2 * m)
    perm = np.random.default_rng(seed + 1).permutation(2 * m)
    A = S[perm[:m]]
    B = S[perm[m:]]
    f = _sobol_function(ctx, sigmas)
    fA = f(A)
    fB = f(B)
    var = float(np.var(np.r_[fA, fB]))
    raw = {}
    for i, src in enumerate(sources):
        AB = A.copy()
        AB[:, i] = B[:, i]
        fAB = f(AB)
        if var > 0:
            raw[src] = float(np.mean(fB * (fAB - fA)) / var)
        else:
            raw[src] = 0.0
    sobol_vals = {k: max(0.0, v) for k, v in raw.items()}
    total = sum(sobol_vals.values())
    normalized = False
    if total > 1.0:
        sobol_vals = {k: v / total for k, v in sobol_vals.items()}
        normalized = True
    oat_total = sum(v["cd_sigma_nm"] ** 2 for v in oat.values())
    oat_fraction = {
        k: (v["cd_sigma_nm"] ** 2 / oat_total if oat_total > 0 else 0.0)
        for k, v in oat.items()
    }
    ranked = sorted(
        sources,
        key=lambda k: (sobol_vals.get(k, 0.0), oat[k]["cd_sigma_nm"]),
        reverse=True,
    )
    return {
        "sobol_first_order": {labels.get(k, k): v for k, v in sobol_vals.items()},
        "sobol_first_order_raw": {labels.get(k, k): v for k, v in raw.items()},
        "sobol_sum": float(sum(sobol_vals.values())),
        "sobol_sum_raw": float(sum(raw.values())),
        "sobol_normalized": normalized,
        "sobol_samples": int(m),
        "oat": {labels.get(k, k): v for k, v in oat.items()},
        "oat_variance_fraction": {labels.get(k, k): v for k, v in oat_fraction.items()},
        "ranked_sources": [labels.get(k, k) for k in ranked],
        "ranked_table": [
            {
                "source": labels.get(k, k),
                "sobol_first_order": sobol_vals.get(k, 0.0),
                "oat_cd_sigma_nm": oat[k]["cd_sigma_nm"],
                "oat_variance_fraction": oat_fraction[k],
            }
            for k in ranked
        ],
        "sigmas_3sigma": sigmas,
        "meef": ctx["meef"],
        "dose_sensitivity_nm_per_ln_dose": ctx["dose_sensitivity_nm_per_ln_dose"],
        "seed": int(seed),
    }


def yield_vs_parameter(
    fem: FEM,
    sigmas: Dict[str, float] | None = None,
    *,
    parameter: str = "dose_pct",
    values: Sequence[float] | None = None,
    n_samples: int = 20_000,
    seed: int = 2026,
    target_yield: float = 0.997,
    meef: float | None = None,
    others_zero: bool = False,
) -> Dict[str, Any]:
    """Yield loss as one 3-sigma process-control parameter is swept.

    Common random numbers are used at every point so the curve is smooth and
    monotone wherever the in-spec region is star-shaped around the nominal.
    """
    ctx = prepare_context(fem, meef=meef)
    sigmas = dict(sigmas or {})
    if values is None:
        defaults = {
            "dose_pct": np.linspace(0.0, 12.0, 13),
            "focus_nm": np.linspace(0.0, 200.0, 21),
            "mask_cd_nm": np.linspace(0.0, 8.0, 17),
            "threshold_pct": np.linspace(0.0, 16.0, 17),
        }
        values = defaults.get(parameter)
    if values is None:
        raise ValueError(f"unknown parameter {parameter!r}")
    vals = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    n = int(n_samples)
    base = rng.random((n, 4))
    field = ((np.arange(n) + 0.5) * PHI) % 1.0 - 0.5
    base = np.column_stack([base, field + 0.5])
    yields = []
    for v in vals:
        s = dict(sigmas)
        if others_zero:
            for k in ("dose_pct", "focus_nm", "mask_cd_nm", "threshold_pct"):
                if k != parameter:
                    s[k] = 0.0
        s[parameter] = float(v)
        phys = _physical_from_unit(base, ctx, s)
        cd, status = _predict(ctx, phys)
        summary = _summarise(cd, status, ctx, n_samples=n)
        yields.append(summary["yield"])
    yields = np.asarray(yields)
    budget = float("nan")
    status_str = "not_reached"
    below = np.flatnonzero(yields < target_yield)
    if below.size:
        k = int(below[0])
        if k == 0:
            budget = float(vals[0])
            status_str = "already_below_at_minimum"
        else:
            x0, x1 = vals[k - 1], vals[k]
            y0, y1 = yields[k - 1], yields[k]
            if y1 != y0:
                budget = float(x0 + (target_yield - y0) * (x1 - x0) / (y1 - y0))
            else:
                budget = float(x0)
            status_str = "ok"
    else:
        budget = float(vals[-1])
    return {
        "parameter": parameter,
        "values": vals,
        "yield": yields,
        "target_yield": float(target_yield),
        "budget_3sigma": budget,
        "budget_status": status_str,
        "n_samples": n,
        "seed": int(seed),
        "sigmas_3sigma": sigmas,
        "others_zero": bool(others_zero),
        "meef": ctx["meef"],
    }


SUMMARY_COLUMNS = [
    "pattern",
    "n_samples",
    "yield",
    "cd_mean_nm",
    "cd_sigma_nm",
    "cd_3sigma_low_nm",
    "cd_3sigma_high_nm",
    "loss_cd_too_small",
    "loss_cd_too_large",
    "loss_no_print",
    "loss_bridge",
    "loss_out_of_range",
    "loss_other",
    "meef",
    "dose_sensitivity_nm_per_ln_dose",
    "interp_rms_error_nm",
    "interp_max_error_nm",
    "verification_n",
    "sobol_dose",
    "sobol_focus",
    "sobol_mask_cd",
    "sobol_resist_threshold",
    "sobol_sum",
    "sobol_ranking",
    "budget_dose_3sigma_pct",
    "budget_focus_3sigma_nm",
    "budget_mask_cd_3sigma_nm",
    "budget_threshold_3sigma_pct",
]


def summary_row(
    yield_result: Dict[str, Any],
    sens_result: Dict[str, Any],
    budgets: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    loss = yield_result["failure_fractions"]
    ver = yield_result["verification"]
    sob = sens_result["sobol_first_order"]
    return {
        "pattern": yield_result.get("pattern", ""),
        "n_samples": yield_result["n_samples"],
        "yield": yield_result["yield"],
        "cd_mean_nm": yield_result["cd_mean_nm"],
        "cd_sigma_nm": yield_result["cd_sigma_nm"],
        "cd_3sigma_low_nm": yield_result["cd_3sigma_low_nm"],
        "cd_3sigma_high_nm": yield_result["cd_3sigma_high_nm"],
        "loss_cd_too_small": loss["cd_too_small"],
        "loss_cd_too_large": loss["cd_too_large"],
        "loss_no_print": loss["no_print"],
        "loss_bridge": loss["bridge"],
        "loss_out_of_range": loss["out_of_range"],
        "loss_other": loss["other"],
        "meef": yield_result.get("meef"),
        "dose_sensitivity_nm_per_ln_dose": yield_result.get(
            "dose_sensitivity_nm_per_ln_dose"
        ),
        "interp_rms_error_nm": ver.get("interp_rms_error_nm"),
        "interp_max_error_nm": ver.get("interp_max_error_nm"),
        "verification_n": ver.get("n_verified"),
        "sobol_dose": sob.get("dose"),
        "sobol_focus": sob.get("focus"),
        "sobol_mask_cd": sob.get("mask_cd"),
        "sobol_resist_threshold": sob.get("resist_threshold"),
        "sobol_sum": sens_result.get("sobol_sum"),
        "sobol_ranking": " > ".join(sens_result.get("ranked_sources", [])),
        "budget_dose_3sigma_pct": budgets.get("dose_pct", {}).get("budget_3sigma"),
        "budget_focus_3sigma_nm": budgets.get("focus_nm", {}).get("budget_3sigma"),
        "budget_mask_cd_3sigma_nm": budgets.get("mask_cd_nm", {}).get("budget_3sigma"),
        "budget_threshold_3sigma_pct": budgets.get("threshold_pct", {}).get(
            "budget_3sigma"
        ),
    }


def write_summary_csv(rows: Iterable[Dict[str, Any]], path: str) -> None:
    """Write (or update) yield_summary.csv, one row per pattern."""
    import csv
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    existing: dict[str, Dict[str, Any]] = {}
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                existing[r.get("pattern", "")] = r
    for r in rows:
        existing[str(r.get("pattern", ""))] = {
            k: jsonable(r.get(k)) for k in SUMMARY_COLUMNS
        }
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for key in sorted(existing):
            writer.writerow(existing[key])
