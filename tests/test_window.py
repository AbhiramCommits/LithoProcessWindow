"""Process-window extraction checks on synthetic and real FEM surfaces."""

from dataclasses import replace

import numpy as np
import pytest

from litho.calibrate import calibrate_threshold
from litho.config import load_config
from litho.patterns import build_pattern
from litho.window import (
    bossung_curves,
    el_dof_curve,
    focus_exposure_matrix,
    max_dof_at_el,
    max_ellipse,
    max_rectangle,
    spec_mask,
)


@pytest.fixture(scope="module")
def dense():
    cfg = load_config("configs/arf_immersion.yaml")
    mask = build_pattern("dense_45nm")
    cal = calibrate_threshold(mask, cfg.optical, cfg.resist, 45.0)
    resist = replace(cfg.resist, threshold=cal["threshold"])
    doses = np.linspace(0.8, 1.2, 21)
    focus = np.linspace(-120.0, 120.0, 25)
    fem = focus_exposure_matrix(
        mask,
        cfg.optical,
        resist,
        doses,
        focus,
        meta={"target_cd_nm": 45.0, "cd_tolerance_pct": 10.0},
    )
    return cfg, mask, resist, fem


def test_max_rectangle_exact_on_synthetic_mask():
    doses = np.linspace(0.8, 1.2, 21)
    focus = np.linspace(-100.0, 100.0, 21)
    spec = np.zeros((21, 21), dtype=bool)
    spec[4:9, 3:14] = True       # main block: dose rows 4..8, focus cols 3..13
    spec[15:18, 1:4] = True      # disconnected smaller block
    r = max_rectangle(spec, doses, focus)
    exp_el = 100.0 * (doses[8] - doses[4]) / (0.5 * (doses[8] + doses[4]))
    exp_dof = focus[13] - focus[3]
    assert r["i1"] == 4 and r["i2"] == 8
    assert r["j1"] == 3 and r["j2"] == 13
    assert abs(r["el_pct"] - exp_el) < 1e-9
    assert abs(r["dof_nm"] - exp_dof) < 1e-9
    assert abs(r["center_dose"] - 0.5 * (doses[4] + doses[8])) < 1e-12
    assert abs(r["center_focus_nm"] - 0.5 * (focus[3] + focus[13])) < 1e-12


def test_max_rectangle_does_not_use_bounding_box_of_concave_region():
    doses = np.arange(1, 11, dtype=float)
    focus = np.arange(1, 11, dtype=float)
    spec = np.zeros((10, 10), dtype=bool)
    spec[1:9, 1:4] = True        # vertical arm
    spec[1:4, 1:9] = True        # horizontal arm
    r = max_rectangle(spec, doses, focus)
    # Best rectangle is the horizontal arm, not the 8 x 8 bounding box.
    assert (r["i1"], r["i2"], r["j1"], r["j2"]) == (1, 3, 1, 8)
    exp_el = 100.0 * (doses[3] - doses[1]) / (0.5 * (doses[3] + doses[1]))
    exp_dof = focus[8] - focus[1]
    assert r["area"] == pytest.approx(exp_el * exp_dof, rel=1e-12)


def test_el_dof_curve_monotonically_non_increasing(dense):
    _, _, _, fem = dense
    spec = spec_mask(fem)
    curve = el_dof_curve(spec, fem.doses, fem.focus)
    dof = curve["dof_nm"]
    for a, b in zip(dof[:-1], dof[1:]):
        if np.isfinite(a) and np.isfinite(b):
            assert b <= a + 1e-12
    assert np.isfinite(dof[0])
    assert dof[0] >= dof[4]  # 1% EL vs 5% EL


def test_dense_bossung_is_smile_shaped(dense):
    _, _, _, fem = dense
    bc = bossung_curves(fem, degree=2)
    i = int(np.argmin(np.abs(fem.doses - 1.0)))
    curvature = bc["curvature_at_best_focus_nm_per_nm2"][i]
    cd = fem.cd[i]
    assert curvature > 1e-5, curvature
    assert cd[np.argmin(np.abs(fem.focus))] + 0.3 < cd[0]
    assert cd[np.argmin(np.abs(fem.focus))] + 0.3 < cd[-1]
    assert bc["r2"][i] > 0.9, bc["r2"][i]


def test_shrinking_cd_tolerance_never_grows_window(dense):
    _, _, _, fem = dense
    areas = []
    for tol in (20.0, 10.0, 5.0, 3.0):
        spec = spec_mask(fem, cd_tolerance_pct=tol)
        areas.append(max_rectangle(spec, fem.doses, fem.focus)["area"])
    assert all(areas[i + 1] <= areas[i] + 1e-9 for i in range(len(areas) - 1))
    assert areas[0] >= areas[-1]
    dof5_tight = max_dof_at_el(
        spec_mask(fem, cd_tolerance_pct=5.0), fem.doses, fem.focus, 5.0
    )
    dof5_loose = max_dof_at_el(
        spec_mask(fem, cd_tolerance_pct=10.0), fem.doses, fem.focus, 5.0
    )
    # A tighter spec may make the target EL unachievable (NaN); it must never
    # produce a larger usable DOF.
    assert not (np.isfinite(dof5_tight) and dof5_tight > dof5_loose + 1e-9)


def test_max_ellipse_is_feasible_and_inside_domain(dense):
    _, _, _, fem = dense
    spec = spec_mask(fem)
    e = max_ellipse(spec, fem.doses, fem.focus)
    assert e["status"] == "ok"
    assert e["area"] > 0 and np.isfinite(e["el_pct"]) and np.isfinite(e["dof_nm"])
    dd, ff = np.meshgrid(fem.doses, fem.focus, indexing="ij")
    cx, cy = e["center_dose"], e["center_focus_nm"]
    ad = cx * e["semi_axis_dose_pct_of_center"] / 100.0
    af = e["semi_axis_focus_nm"]
    inside = ((dd - cx) / ad) ** 2 + ((ff - cy) / af) ** 2 <= 1.0 + 1e-9
    assert np.all(spec[inside])
    assert cx - ad >= fem.doses.min() - 1e-9
    assert cx + ad <= fem.doses.max() + 1e-9
    assert cy - af >= fem.focus.min() - 1e-9
    assert cy + af <= fem.focus.max() + 1e-9


def test_max_ellipse_on_rectangular_block_approaches_pi_over_4():
    doses = np.linspace(0.8, 1.2, 41)
    focus = np.linspace(-100.0, 100.0, 41)
    spec = np.zeros((41, 41), dtype=bool)
    spec[8:33, 6:35] = True
    rect = max_rectangle(spec, doses, focus)
    ell = max_ellipse(spec, doses, focus)
    # Guard band and sampling keep the ellipse slightly below pi/4 of the
    # largest rectangle, but it must be in the right ballpark.
    ratio = ell["area"] / rect["area"]
    assert 0.6 < ratio <= 1.15, ratio
