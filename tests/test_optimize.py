"""Differentiable-model gradient checks and optimisation behaviour."""

import numpy as np
import pytest

from litho.config import load_config
from litho.experiments import build_fem
from litho.optimize import (
    build_torch_model,
    optimize_mask,
    optimize_pattern,
    optimize_setpoint,
    verify_gradients,
)
from litho.window import max_rectangle, spec_mask


@pytest.fixture(scope="module")
def cfg():
    return load_config("configs/arf_immersion.yaml")


@pytest.fixture(scope="module")
def dense_fem(cfg):
    return build_fem(
        "dense_45nm",
        cfg,
        np.linspace(0.8, 1.2, 21),
        np.linspace(-120.0, 120.0, 25),
        mask_cd_offsets=(-3.0, 0.0, 3.0),
    )


def test_gradient_check_autograd_vs_finite_difference(cfg):
    g = verify_gradients(cfg=cfg)
    assert g["max_relative_error"] < 1e-2, g["relative_error"]
    assert g["loss_abs_difference"] < 1e-8
    for key in ("dose", "focus_nm", "bias_nm", "sraf_width_nm", "sraf_offset_nm"):
        assert key in g["autograd"]
        assert abs(g["autograd"][key] - g["finite_difference"][key]) < 1e-4 * max(
            1.0, abs(g["finite_difference"][key])
        )


def test_setpoint_optimizer_reduces_loss_and_stays_in_window(cfg, dense_fem):
    spec = spec_mask(dense_fem)
    rect = max_rectangle(spec, dense_fem.doses, dense_fem.focus)
    model = build_torch_model("dense_45nm", cfg)
    res = optimize_setpoint(model, iterations=60, seed=2026)
    assert res["final_loss"] < res["initial_loss"]
    d_lo, d_hi = rect["dose_range"]
    f_lo, f_hi = rect["focus_range"]
    assert d_lo - 1e-9 <= res["dose"] <= d_hi + 1e-9, (res["dose"], rect)
    assert f_lo - 1e-9 <= res["focus_nm"] <= f_hi + 1e-9, (res["focus_nm"], rect)


def test_mask_optimizer_strictly_reduces_objective(cfg):
    model = build_torch_model("semi_isolated_50nm", cfg)
    res0 = optimize_setpoint(model, iterations=30, seed=2026)
    res = optimize_mask(
        model, dose=res0["dose"], focus_nm=res0["focus_nm"], iterations=120, seed=2026
    )
    assert res["final_loss"] < res["initial_loss"]
    assert res["sraf_width_nm"] >= 0.0


def test_optimized_yield_at_least_baseline(cfg):
    doses = np.linspace(0.85, 1.15, 15)
    focus = np.linspace(-100.0, 100.0, 17)
    fem = build_fem(
        "semi_isolated_50nm", cfg, doses, focus, mask_cd_offsets=(-3.0, 0.0, 3.0)
    )
    from litho.yield_model import monte_carlo_yield

    proc = cfg.process
    sig = {
        "dose_pct": proc.dose_3sigma_pct,
        "focus_nm": proc.focus_3sigma_nm,
        "mask_cd_nm": proc.mask_cd_3sigma_nm,
        "threshold_pct": proc.threshold_3sigma_pct,
        "topography_nm": proc.topography_nm,
        "tilt_nm_per_mm": proc.tilt_nm_per_mm,
    }
    base = monte_carlo_yield(
        fem, sig, n_samples=3000, seed=11, verification_fraction=0.0
    )
    res = optimize_pattern(
        "semi_isolated_50nm",
        cfg,
        baseline_fem=fem,
        baseline_yield=base,
        seed=11,
        iterations=120,
        n_samples_yield=3000,
    )
    assert res["optimized"]["yield"]["yield"] >= base["yield"] - 1e-12
    assert res["mask"]["sraf_width_nm"] >= 0.0
