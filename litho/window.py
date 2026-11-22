"""Focus-exposure matrix (FEM) and process-window extraction."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence

import numpy as np
from scipy.optimize import minimize

from .config import OpticalConfig, ResistConfig
from .imaging import abbe_image
from .masks import Mask, _as_mask, with_bias
from .metrology import measure_cd, nilS
from .resist import develop


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    return str(obj)


@dataclass
class FEM:
    doses: np.ndarray
    focus: np.ndarray
    cd: np.ndarray
    nils: np.ndarray
    status: np.ndarray
    meta: Dict[str, Any] = field(default_factory=dict)
    mask_cd_offsets: np.ndarray | None = None
    cd_mask: np.ndarray | None = None
    status_mask: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.doses = np.asarray(self.doses, dtype=float)
        self.focus = np.asarray(self.focus, dtype=float)
        self.cd = np.asarray(self.cd, dtype=float)
        self.nils = np.asarray(self.nils, dtype=float)
        self.status = np.asarray(self.status).astype(str)
        if self.cd.shape != (self.doses.size, self.focus.size):
            raise ValueError("CD grid shape must be (n_doses, n_focus)")
        if self.mask_cd_offsets is not None:
            self.mask_cd_offsets = np.asarray(self.mask_cd_offsets, dtype=float)
            if self.cd_mask is not None:
                self.cd_mask = np.asarray(self.cd_mask, dtype=float)
                if self.cd_mask.shape != (
                    self.mask_cd_offsets.size, self.doses.size, self.focus.size
                ):
                    raise ValueError("cd_mask shape must be (n_mask, n_doses, n_focus)")
                if not np.any(np.abs(self.mask_cd_offsets) < 1e-12):
                    raise ValueError("mask_cd_offsets must include the nominal 0 point")
            if self.status_mask is not None:
                self.status_mask = np.asarray(self.status_mask).astype(str)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        mask = self.meta.get("_mask")
        payload = {
            "doses": self.doses,
            "focus": self.focus,
            "cd": self.cd,
            "nils": self.nils,
            "status": self.status,
            "meta_json": np.asarray(json.dumps(_jsonable(self.meta), sort_keys=True)),
        }
        if self.mask_cd_offsets is not None:
            payload["mask_cd_offsets"] = self.mask_cd_offsets
        if self.cd_mask is not None:
            payload["cd_mask"] = self.cd_mask
        if self.status_mask is not None:
            payload["status_mask"] = self.status_mask
        if isinstance(mask, Mask):
            payload["mask_transmission"] = mask.transmission
            payload["mask_meta_json"] = np.asarray(
                json.dumps(_jsonable(mask.meta), sort_keys=True)
            )
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: str | Path) -> "FEM":
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta_json"]))
            if "mask_transmission" in z:
                meta["_mask"] = Mask(
                    np.asarray(z["mask_transmission"]),
                    json.loads(str(z["mask_meta_json"])),
                )
            return cls(
                doses=np.asarray(z["doses"]),
                focus=np.asarray(z["focus"]),
                cd=np.asarray(z["cd"]),
                nils=np.asarray(z["nils"]),
                status=np.asarray(z["status"]),
                meta=meta,
                mask_cd_offsets=np.asarray(z["mask_cd_offsets"])
                if "mask_cd_offsets" in z
                else None,
                cd_mask=np.asarray(z["cd_mask"]) if "cd_mask" in z else None,
                status_mask=np.asarray(z["status_mask"])
                if "status_mask" in z
                else None,
            )

    @property
    def target_cd_nm(self) -> float | None:
        v = self.meta.get("target_cd_nm")
        return None if v is None else float(v)

    def at(self, i: int, j: int) -> Dict[str, Any]:
        return {
            "dose": float(self.doses[i]),
            "focus_nm": float(self.focus[j]),
            "cd_nm": float(self.cd[i, j]),
            "nils": float(self.nils[i, j]),
            "status": str(self.status[i, j]),
        }


def _focus_job(args: tuple) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    idx, mask, optical_cfg, resist_cfg, doses, z, model = args
    m = _as_mask(mask)
    grid = float(m.meta.get("grid_nm", 1.0))
    ft = str(m.meta.get("feature_type", "line_space"))
    pitch = m.meta.get("pitch_nm")
    periodic = bool(m.meta.get("periodic", False))
    intensity = abbe_image(m, optical_cfg, z)
    cd = np.full(len(doses), np.nan)
    nils = np.full(len(doses), np.nan)
    status = np.empty(len(doses), dtype="<U24")
    for i, d in enumerate(doses):
        if model == "threshold":
            from .resist import threshold_cd

            res = threshold_cd(
                intensity, d, resist_cfg, grid, ft, pitch_nm=pitch, periodic=periodic
            )
        else:
            profile = develop(intensity, d, resist_cfg, grid, periodic)
            res = measure_cd(profile, grid_nm=grid, feature_type=ft, pitch_nm=pitch)
        cd[i] = res.cd_nm
        status[i] = res.status
        if np.isfinite(res.cd_nm):
            nils[i] = nilS(intensity, grid, res.cd_nm, ft)
    return idx, cd, nils, status


def focus_exposure_matrix(
    mask: Mask | Dict[str, Any] | np.ndarray,
    optical_cfg: OpticalConfig,
    resist_cfg: ResistConfig,
    doses: Sequence[float],
    defocus_values: Sequence[float],
    *,
    n_jobs: int = 1,
    model: str = "develop",
    meta: Dict[str, Any] | None = None,
) -> FEM:
    """Build a dose x focus CD/NILS matrix.

    Aerial images are computed once per focus value; the dose sweep is then
    pure resist/measurement work.  ``n_jobs > 1`` distributes focus values
    over processes.
    """
    m = _as_mask(mask)
    doses = np.asarray(doses, dtype=float)
    focus = np.asarray(defocus_values, dtype=float)
    order = np.argsort(focus)
    if not np.array_equal(order, np.arange(focus.size)):
        focus = focus[order]
        reorder = True
    else:
        reorder = False
    t0 = time.perf_counter()
    results = [None] * focus.size
    if n_jobs != 1:
        import concurrent.futures
        import os

        max_workers = os.cpu_count() if n_jobs < 0 else int(n_jobs)
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as ex:
            futs = [
                ex.submit(
                    _focus_job,
                    (j, m, optical_cfg, resist_cfg, doses, float(z), model),
                )
                for j, z in enumerate(focus)
            ]
            for fut in futs:
                idx, cd, nils, status = fut.result()
                results[idx] = (cd, nils, status)
    else:
        for j, z in enumerate(focus):
            idx, cd, nils, status = _focus_job(
                (j, m, optical_cfg, resist_cfg, doses, float(z), model)
            )
            results[idx] = (cd, nils, status)

    cd_grid = np.array([r[0] for r in results], dtype=float).T
    nils_grid = np.array([r[1] for r in results], dtype=float).T
    status_grid = np.array([r[2] for r in results]).T
    runtime = time.perf_counter() - t0
    if reorder:
        # results were computed for sorted focus, so the stack is already sorted
        pass
    full_meta: Dict[str, Any] = dict(meta or {})
    full_meta.update(
        {
            "target_cd_nm": full_meta.get(
                "target_cd_nm", m.meta.get("target_cd_nm", m.meta.get("cd_nm"))
            ),
            "cd_tolerance_pct": full_meta.get("cd_tolerance_pct", 10.0),
            "nominal_dose": full_meta.get("nominal_dose", 1.0),
            "nominal_focus_nm": full_meta.get("nominal_focus_nm", 0.0),
            "grid_nm": float(m.meta.get("grid_nm", 1.0)),
            "pitch_nm": m.meta.get("pitch_nm"),
            "feature_type": m.meta.get("feature_type"),
            "optical": optical_cfg.to_dict(),
            "resist": resist_cfg.to_dict(),
            "mask_meta": m.meta,
            "model": model,
            "n_doses": int(doses.size),
            "n_focus": int(focus.size),
            "runtime_s": float(runtime),
            "fem_samples": int(doses.size * focus.size),
            "n_jobs": int(n_jobs),
            "_mask": m,
        }
    )
    return FEM(doses=doses, focus=focus, cd=cd_grid, nils=nils_grid,
               status=status_grid, meta=full_meta)


def bossung_curves(fem: FEM, degree: int = 4) -> Dict[str, Any]:
    """CD-vs-focus curves and per-dose polynomial fits."""
    nd, nf = fem.cd.shape
    coeffs = np.full((nd, degree + 1), np.nan)
    r2 = np.full(nd, np.nan)
    curvature = np.full(nd, np.nan)
    for i in range(nd):
        y = fem.cd[i]
        ok = np.isfinite(y)
        if ok.sum() >= 2:
            deg = min(degree, int(ok.sum()) - 1)
            c = np.polyfit(fem.focus[ok], y[ok], deg)
            coeffs[i, degree - deg:] = c
            pred = np.polyval(c, fem.focus[ok])
            ss_res = np.sum((y[ok] - pred) ** 2)
            ss_tot = np.sum((y[ok] - np.mean(y[ok])) ** 2)
            r2[i] = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
            z0 = 0.0
            # second derivative at best focus (0 nm) of the fitted polynomial
            d2 = 0.0
            for k, cc in enumerate(c):
                power = deg - k
                if power >= 2:
                    d2 += cc * power * (power - 1) * z0 ** (power - 2)
            curvature[i] = d2
    return {
        "focus": fem.focus,
        "doses": fem.doses,
        "cd": fem.cd,
        "coeffs": coeffs,
        "degree": degree,
        "r2": r2,
        "curvature_at_best_focus_nm_per_nm2": curvature,
    }


def spec_mask(
    fem: FEM,
    target_cd: float | None = None,
    cd_tolerance_pct: float | None = None,
) -> np.ndarray:
    target = target_cd if target_cd is not None else fem.target_cd_nm
    tol = (
        cd_tolerance_pct
        if cd_tolerance_pct is not None
        else fem.meta.get("cd_tolerance_pct", 10.0)
    )
    if target is None:
        raise ValueError("target CD is required")
    tol_nm = abs(float(target) * float(tol) / 100.0)
    return (
        np.isfinite(fem.cd)
        & (np.abs(fem.cd - float(target)) <= tol_nm)
        & (fem.status == "ok")
    )


def _rectangles(spec: np.ndarray, doses: np.ndarray, focus: np.ndarray):
    """Yield every maximal-in-focus rectangle for each dose interval."""
    nd, nf = spec.shape
    for i1 in range(nd):
        row_ok = spec[i1].copy()
        for i2 in range(i1, nd):
            if i2 > i1:
                row_ok &= spec[i2]
            if not np.any(row_ok):
                continue
            padded = np.concatenate(([False], row_ok, [False]))
            edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
            for a, b in zip(edges[0::2], edges[1::2]):
                j1, j2 = int(a), int(b) - 1
                d_lo, d_hi = float(doses[i1]), float(doses[i2])
                d_center = 0.5 * (d_lo + d_hi)
                el = 100.0 * (d_hi - d_lo) / d_center if d_center > 0 else 0.0
                f_lo, f_hi = float(focus[j1]), float(focus[j2])
                dof = abs(f_hi - f_lo)
                yield {
                    "i1": i1,
                    "i2": i2,
                    "j1": j1,
                    "j2": j2,
                    "dose_range": (d_lo, d_hi),
                    "center_dose": d_center,
                    "el_pct": el,
                    "focus_range": (min(f_lo, f_hi), max(f_lo, f_hi)),
                    "center_focus_nm": 0.5 * (f_lo + f_hi),
                    "dof_nm": dof,
                    "area": el * dof,
                }


def max_rectangle(
    spec: np.ndarray,
    doses: Sequence[float],
    focus: Sequence[float],
) -> Dict[str, Any]:
    """Largest area axis-aligned in-spec rectangle.

    Exhaustive over all dose intervals and all contiguous focus runs
    (equivalent to the largest-rectangle-in-histogram construction), so the
    result is exact on the sampled grid.  Returns ``dof_nm``, ``el_pct``,
    ``center_dose``, ``center_focus_nm`` and the physical ``area``
    (%-dose x nm).
    """
    spec = np.asarray(spec, dtype=bool)
    doses = np.asarray(doses, dtype=float)
    focus = np.asarray(focus, dtype=float)
    best = None
    for r in _rectangles(spec, doses, focus):
        key = (r["area"], r["el_pct"], r["dof_nm"])
        if best is None or key > (best["area"], best["el_pct"], best["dof_nm"]):
            best = r
    if best is None:
        return {
            "dof_nm": float("nan"),
            "el_pct": float("nan"),
            "center_dose": float("nan"),
            "center_focus_nm": float("nan"),
            "area": 0.0,
            "status": "no_in_spec_region",
        }
    best = dict(best)
    best["status"] = "ok"
    return best


def max_ellipse(
    spec: np.ndarray,
    doses: Sequence[float],
    focus: Sequence[float],
    *,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Largest in-spec axis-aligned ellipse, by SLSQP from multiple starts.

    The ellipse is parameterised as

        ((d - c_d)/(c_d * a_pct/100))^2 + ((f - c_f)/a_f)^2 <= 1

    where ``a_pct`` is the semi-axis in percent of the centre dose and ``a_f``
    is the semi-axis in nm.  Reported ``el_pct`` and ``dof_nm`` are full
    widths, and ``area`` is ``pi * a_pct * a_f`` in (%-dose x nm).  The fit is
    made against the sampled spec contour plus a half-cell guard band and is
    refined with Nelder-Mead from a grid of in-spec centres and aspect ratios.
    """
    spec = np.asarray(spec, dtype=bool)
    doses = np.asarray(doses, dtype=float)
    focus = np.asarray(focus, dtype=float)
    if not np.any(spec):
        return {
            "dof_nm": float("nan"),
            "el_pct": float("nan"),
            "center_dose": float("nan"),
            "center_focus_nm": float("nan"),
            "area": 0.0,
            "status": "no_in_spec_region",
        }
    dd, ff = np.meshgrid(doses, focus, indexing="ij")
    pts = np.column_stack([dd.ravel(), ff.ravel()])
    bad = ~spec.ravel()
    out_pts = pts[bad]
    good_pts = pts[~bad]
    # Guard band: an out-of-spec sample represents its whole cell.  Excluding
    # the four cell corners (half a grid step away) keeps the fitted ellipse
    # from exploiting the gap between samples, matching the conservative
    # rectangle convention.
    if out_pts.size:
        hd = 0.5 * float(np.median(np.diff(doses))) if doses.size > 1 else 0.0
        hf = 0.5 * float(np.median(np.diff(focus))) if focus.size > 1 else 0.0
        guarded = []
        for sgn_d, sgn_f in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            guarded.append(out_pts + np.array([sgn_d * hd, sgn_f * hf]))
        out_pts = np.vstack([out_pts] + guarded)

    d_min, d_max = float(np.min(doses)), float(np.max(doses))
    f_min, f_max = float(np.min(focus)), float(np.max(focus))
    hd = float(np.median(np.diff(doses))) if doses.size > 1 else 0.02
    hf = float(np.median(np.diff(focus))) if focus.size > 1 else 1.0

    def scale_for(cd: float, cf: float, r: float) -> float:
        """Max focus semi-axis for an ellipse of aspect ratio r (%/nm)."""
        if cd <= 0 or r <= 0:
            return 0.0
        xp = 100.0 * (out_pts[:, 0] - cd) / cd
        dy = out_pts[:, 1] - cf
        q = np.sqrt((xp / r) ** 2 + dy**2)
        s = float(np.min(q))
        s = min(s, cf - f_min, f_max - cf)
        s = min(s, 100.0 * (cd - d_min) / (cd * r),
                100.0 * (d_max - cd) / (cd * r))
        return max(s, 0.0)

    def center_in_spec(cd: float, cf: float) -> bool:
        i = int(np.argmin(np.abs(doses - cd)))
        j = int(np.argmin(np.abs(focus - cf)))
        return bool(spec[i, j])

    # Coarse grid over in-spec centres and aspect ratios.
    r_grid = np.geomspace(5e-4, 0.2, 25)
    centers = good_pts
    if centers.shape[0] > 160:
        step = max(1, centers.shape[0] // 160)
        centers = centers[::step]
    rect = max_rectangle(spec, doses, focus)
    if np.isfinite(rect["center_dose"]):
        centers = np.vstack([[rect["center_dose"], rect["center_focus_nm"]], centers])
    candidates = []
    for cd, cf in centers:
        if cd <= 0 or not center_in_spec(cd, cf):
            continue
        xp = 100.0 * (out_pts[:, 0] - cd) / cd
        dy = out_pts[:, 1] - cf
        q = np.sqrt((xp[None, :] / r_grid[:, None]) ** 2 + dy[None, :] ** 2)
        s = q.min(axis=1)
        s = np.minimum(s, cf - f_min)
        s = np.minimum(s, f_max - cf)
        s = np.minimum(s, 100.0 * (cd - d_min) / (cd * r_grid))
        s = np.minimum(s, 100.0 * (d_max - cd) / (cd * r_grid))
        area = np.pi * r_grid * np.maximum(s, 0.0) ** 2
        k = int(np.argmax(area))
        if area[k] > 0:
            candidates.append((float(area[k]), float(cd), float(cf), float(r_grid[k])))
    if not candidates:
        return {
            "dof_nm": float("nan"),
            "el_pct": float("nan"),
            "center_dose": float("nan"),
            "center_focus_nm": float("nan"),
            "area": 0.0,
            "status": "optimization_failed",
        }
    candidates.sort(reverse=True)

    def objective(p):
        cd, cf, logr = p
        if cd <= 0 or not center_in_spec(cd, cf):
            return 1e9
        r = 10.0**logr
        s = scale_for(cd, cf, r)
        return -np.pi * r * s * s

    bounds = [
        (d_min, d_max),
        (f_min, f_max),
        (np.log10(5e-4), np.log10(0.2)),
    ]
    best = None
    for area0, cd0, cf0, r0 in candidates[:3]:
        x0 = np.array([cd0, cf0, np.log10(r0)])
        simplex = np.vstack([
            x0,
            x0 + [0.5 * hd, 0.0, 0.0],
            x0 + [0.0, 0.5 * hf, 0.0],
            x0 + [0.0, 0.0, 0.07],
        ])
        try:
            res = minimize(
                objective,
                x0,
                method="Nelder-Mead",
                bounds=bounds,
                options={
                    "maxiter": 500,
                    "xatol": 1e-5,
                    "fatol": 1e-6,
                    "initial_simplex": simplex,
                },
            )
            p = res.x
        except Exception:
            p = x0
        cd, cf, logr = p
        if not (np.isfinite(cd) and np.isfinite(cf) and np.isfinite(logr)):
            continue
        if not center_in_spec(cd, cf):
            continue
        r = 10.0**logr
        s = scale_for(cd, cf, r)
        a_pct = r * s
        area = float(np.pi * a_pct * s)
        if best is None or area > best["area"]:
            best = {
                "center_dose": float(cd),
                "center_focus_nm": float(cf),
                "el_pct": float(2.0 * a_pct),
                "dof_nm": float(2.0 * s),
                "area": area,
                "status": "ok",
                "semi_axis_dose_pct_of_center": float(a_pct),
                "semi_axis_focus_nm": float(s),
                "aspect_pct_per_nm": float(r),
                "optimizer": "grid + Nelder-Mead",
                "n_grid_candidates": len(candidates),
            }
    if best is None:
        # Fall back to the best coarse-grid candidate.
        area0, cd0, cf0, r0 = candidates[0]
        s = scale_for(cd0, cf0, r0)
        a_pct = r0 * s
        best = {
            "center_dose": float(cd0),
            "center_focus_nm": float(cf0),
            "el_pct": float(2.0 * a_pct),
            "dof_nm": float(2.0 * s),
            "area": float(np.pi * a_pct * s),
            "status": "ok",
            "semi_axis_dose_pct_of_center": float(a_pct),
            "semi_axis_focus_nm": float(s),
            "aspect_pct_per_nm": float(r0),
            "optimizer": "coarse grid",
            "n_grid_candidates": len(candidates),
        }
    return best


def el_dof_curve(
    spec: np.ndarray,
    doses: Sequence[float],
    focus: Sequence[float],
    el_values: Iterable[float] = range(1, 16),
) -> Dict[str, np.ndarray]:
    """Canonical EL-DOF trade-off: max DOF for each exposure latitude."""
    spec = np.asarray(spec, dtype=bool)
    doses = np.asarray(doses, dtype=float)
    focus = np.asarray(focus, dtype=float)
    els = np.asarray(list(el_values), dtype=float)
    best_dof = np.full(els.size, np.nan)
    best_center = np.full(els.size, np.nan)
    for r in _rectangles(spec, doses, focus):
        for k, e in enumerate(els):
            if r["el_pct"] + 1e-12 >= e and (
                not np.isfinite(best_dof[k]) or r["dof_nm"] > best_dof[k]
            ):
                best_dof[k] = r["dof_nm"]
                best_center[k] = r["center_focus_nm"]
    return {"el_pct": els, "dof_nm": best_dof, "center_focus_nm": best_center}


def max_dof_at_el(
    spec: np.ndarray, doses: Sequence[float], focus: Sequence[float], el_pct: float
) -> float:
    curve = el_dof_curve(spec, doses, focus, [el_pct])
    return float(curve["dof_nm"][0])


def max_el_at_dof(
    spec: np.ndarray, doses: Sequence[float], focus: Sequence[float], dof_nm: float
) -> float:
    """Largest exposure latitude with a usable DOF of at least ``dof_nm``."""
    best = float("nan")
    for r in _rectangles(spec, doses, focus):
        if r["dof_nm"] + 1e-12 >= dof_nm and (
            not np.isfinite(best) or r["el_pct"] > best
        ):
            best = r["el_pct"]
    return float(best)


def mee_window(
    mask: Mask | Dict[str, Any] | np.ndarray,
    optical_cfg: OpticalConfig,
    resist_cfg: ResistConfig,
    target_cd_nm: float | None = None,
    *,
    center_dose: float = 1.0,
    center_focus_nm: float = 0.0,
    delta_nm: float = 1.0,
    model: str = "develop",
) -> Dict[str, Any]:
    """Mask-error-enhancement factor dCD_wafer/dCD_mask at the window centre."""
    m = _as_mask(mask)
    if target_cd_nm is None:
        target_cd_nm = m.meta.get("target_cd_nm", m.meta.get("cd_nm"))
    cd_values = []
    for b in (-delta_nm, delta_nm):
        mb = with_bias(m, b)
        r = _simulate_cd(mb, optical_cfg, resist_cfg, center_dose,
                         center_focus_nm, model)
        cd_values.append(r)
    if not all(np.isfinite(cd_values)):
        return {
            "meef": float("nan"),
            "cd_bias_minus_nm": cd_values[0],
            "cd_bias_plus_nm": cd_values[1],
            "delta_mask_nm": float(delta_nm),
            "status": "measurement_failed",
        }
    meef = (cd_values[1] - cd_values[0]) / (2.0 * delta_nm)
    return {
        "meef": float(meef),
        "cd_bias_minus_nm": float(cd_values[0]),
        "cd_bias_plus_nm": float(cd_values[1]),
        "delta_mask_nm": float(delta_nm),
        "status": "ok",
    }


def _simulate_cd(
    mask: Mask,
    optical_cfg: OpticalConfig,
    resist_cfg: ResistConfig,
    dose: float,
    focus_nm: float,
    model: str = "develop",
) -> float:
    from .resist import threshold_cd

    m = _as_mask(mask)
    grid = float(m.meta.get("grid_nm", 1.0))
    ft = str(m.meta.get("feature_type", "line_space"))
    pitch = m.meta.get("pitch_nm")
    periodic = bool(m.meta.get("periodic", False))
    intensity = abbe_image(m, optical_cfg, focus_nm)
    if model == "threshold":
        return threshold_cd(
            intensity, dose, resist_cfg, grid, ft, pitch_nm=pitch, periodic=periodic
        ).cd_nm
    profile = develop(intensity, dose, resist_cfg, grid, periodic)
    return measure_cd(profile, grid_nm=grid, feature_type=ft, pitch_nm=pitch).cd_nm


def window_summary(
    fem: FEM,
    *,
    target_cd_nm: float | None = None,
    cd_tolerance_pct: float | None = None,
    el_target: float = 5.0,
    dof_target: float = 100.0,
    compute_ellipse: bool = True,
) -> Dict[str, Any]:
    """Convenience bundle: spec mask, rectangle, ellipse, EL-DOF and MEEF."""
    target = target_cd_nm if target_cd_nm is not None else fem.target_cd_nm
    tol = (
        cd_tolerance_pct
        if cd_tolerance_pct is not None
        else fem.meta.get("cd_tolerance_pct", 10.0)
    )
    spec = spec_mask(fem, target, tol)
    rect = max_rectangle(spec, fem.doses, fem.focus)
    ellipse = (
        max_ellipse(spec, fem.doses, fem.focus)
        if compute_ellipse
        else {"area": float("nan"), "status": "not_computed"}
    )
    curve = el_dof_curve(spec, fem.doses, fem.focus)
    dof5 = max_dof_at_el(spec, fem.doses, fem.focus, el_target)
    el100 = max_el_at_dof(spec, fem.doses, fem.focus, dof_target)
    mask = fem.meta.get("_mask")
    meef = {"meef": float("nan"), "status": "no_mask"}
    nils_center = float("nan")
    if mask is not None and target is not None:
        optical = OpticalConfig.from_dict(fem.meta["optical"])
        resist = ResistConfig.from_dict(fem.meta["resist"])
        meef = mee_window(
            mask,
            optical,
            resist,
            target,
            center_dose=rect.get("center_dose", 1.0)
            if np.isfinite(rect.get("center_dose", np.nan))
            else 1.0,
            center_focus_nm=rect.get("center_focus_nm", 0.0)
            if np.isfinite(rect.get("center_focus_nm", np.nan))
            else 0.0,
            model=fem.meta.get("model", "develop"),
        )
        i = int(np.argmin(np.abs(fem.doses - fem.meta.get("nominal_dose", 1.0))))
        j = int(np.argmin(np.abs(fem.focus - fem.meta.get("nominal_focus_nm", 0.0))))
        nils_center = float(fem.nils[i, j])
    return {
        "spec_mask": spec,
        "spec_fraction": float(np.mean(spec)),
        "rectangle": rect,
        "ellipse": ellipse,
        "el_dof": curve,
        "dof_at_el_target_nm": dof5,
        "el_at_dof_target_pct": el100,
        "meef": meef,
        "nils_at_nominal": nils_center,
        "target_cd_nm": target,
        "cd_tolerance_pct": tol,
        "el_target_pct": el_target,
        "dof_target_nm": dof_target,
    }
