"""Monte-Carlo yield, Sobol sensitivity, and interpolation accuracy checks."""

import numpy as np
import pytest

from litho.config import load_config
from litho.experiments import build_fem
from litho.yield_model import (
    monte_carlo_yield,
    prepare_context,
    sensitivity,
    yield_vs_parameter,
)


@pytest.fixture(scope="module")
def dense_fem():
    cfg = load_config("configs/arf_immersion.yaml")
    return build_fem(
        "dense_45nm",
        cfg,
        np.linspace(0.8, 1.2, 21),
        np.linspace(-120.0, 120.0, 25),
        mask_cd_offsets=(-3.0, 0.0, 3.0),
    )


DEFAULT = {
    "dose_pct": 3.0,
    "focus_nm": 45.0,
    "mask_cd_nm": 1.5,
    "threshold_pct": 2.0,
}


def test_zero_sigma_yield_is_one(dense_fem):
    zeros = {"dose_pct": 0.0, "focus_nm": 0.0,
             "mask_cd_nm": 0.0, "threshold_pct": 0.0}
    mc = monte_carlo_yield(
        dense_fem, zeros, n_samples=2000, seed=1, verification_fraction=0.0
    )
    assert mc["yield"] == 1.0
    assert abs(mc["cd_mean_nm"] - 45.0) < 0.2
    assert mc["failure_fractions"]["no_print"] == 0.0
    assert mc["failure_fractions"]["bridge"] == 0.0


@pytest.mark.parametrize(
    "parameter,values",
    [
        ("dose_pct", [0.0, 2.0, 4.0, 6.0, 8.0]),
        ("focus_nm", [0.0, 50.0, 100.0, 150.0]),
        ("mask_cd_nm", [0.0, 0.5, 1.0, 1.5, 2.0]),
        ("threshold_pct", [0.0, 2.0, 4.0, 6.0, 8.0]),
    ],
)
def test_yield_decreases_monotonically_with_sigma(dense_fem, parameter, values):
    curve = yield_vs_parameter(
        dense_fem,
        DEFAULT,
        parameter=parameter,
        values=values,
        n_samples=4000,
        others_zero=True,
        seed=7,
    )
    y = np.asarray(curve["yield"])
    assert np.all(np.diff(y) <= 1e-12), y
    assert y[0] >= 0.999
    assert y[-1] < y[0]


def test_interpolated_cd_matches_resimulation(dense_fem):
    mc = monte_carlo_yield(
        dense_fem,
        DEFAULT,
        n_samples=2000,
        seed=11,
        verification_fraction=0.02,
        verification_max=200,
    )
    ver = mc["verification"]
    assert ver["status"] == "ok"
    assert ver["n_requested"] == 40
    assert ver["n_verified"] >= 20
    # 1-D interpolation error plus the local threshold linearisation.
    assert ver["interp_rms_error_nm"] < 1.0, ver
    assert ver["interp_max_error_nm"] < 5.0, ver


def test_failure_modes_partition_the_loss(dense_fem):
    mc = monte_carlo_yield(
        dense_fem, DEFAULT, n_samples=5000, seed=3, verification_fraction=0.0
    )
    losses = mc["failure_fractions"]
    assert abs(sum(losses.values()) - (1.0 - mc["yield"])) < 1e-12
    assert 0.0 <= mc["yield"] <= 1.0
    assert mc["cd_3sigma_high_nm"] > mc["cd_3sigma_low_nm"]


def test_sobol_sum_le_one_and_dose_tops_mask_for_high_meef(dense_fem):
    # Same high-MEEF 45 nm pattern, but with tight mask-CD control: the
    # remaining dominant contributor is then dose, not mask CD.
    sig = {
        "dose_pct": 6.0,
        "focus_nm": 30.0,
        "mask_cd_nm": 0.3,
        "threshold_pct": 1.0,
    }
    s = sensitivity(dense_fem, sig, sobol_n=262_144, seed=2026)
    assert s["meef"] > 2.0
    assert s["sobol_sum"] <= 1.0 + 1e-9, s["sobol_sum_raw"]
    assert (
        s["sobol_first_order"]["dose"]
        > s["sobol_first_order"]["mask_cd"]
    ), s["sobol_first_order"]
    assert s["ranked_sources"][0] == "dose"


def test_context_uses_3d_mask_cd_table(dense_fem):
    assert dense_fem.cd_mask is not None
    assert dense_fem.cd_mask.shape == (3, 21, 25)
    ctx = prepare_context(dense_fem)
    assert ctx["use_mask_grid"]
    cd0 = float(ctx["cd_interp"]([[45.0, 1.0, 0.0]])[0])
    assert abs(cd0 - 45.0) < 0.1
    cd_plus = float(ctx["cd_interp"]([[47.0, 1.0, 0.0]])[0])
    assert cd_plus > cd0 + 3.0  # mask CD increase prints a wider line
