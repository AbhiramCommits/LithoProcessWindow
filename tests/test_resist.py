"""Resist development, CD metrology and calibration checks."""

from dataclasses import replace

import numpy as np
import pytest

import litho
from litho.calibrate import calibrate_threshold
from litho.config import load_config
from litho.metrology import measure_cd
from litho.patterns import build_pattern
from litho.resist import threshold_cd


@pytest.fixture(scope="module")
def setup():
    cfg = load_config("configs/arf_immersion.yaml")
    mask = build_pattern("dense_45nm")
    cal = calibrate_threshold(
        mask, cfg.optical, cfg.resist, 45.0, dose=1.0, focus_nm=0.0
    )
    resist = replace(cfg.resist, threshold=cal["threshold"])
    return cfg, mask, resist, cal


def test_calibration_roundtrip_within_0p1nm(setup):
    cfg, mask, resist, cal = setup
    assert abs(cal["roundtrip_error_nm"]) < 0.1
    assert abs(cal["fast_path_error_nm"]) < 0.1
    sim = litho.simulate(mask, cfg.optical, resist, 1.0, 0.0)
    assert abs(sim["cd_nm"] - 45.0) < 0.1
    assert sim["status"] == "ok"


def test_threshold_fast_path_matches_developed_profile(setup):
    cfg, mask, resist, _ = setup
    intensity = litho.abbe_image(mask, cfg.optical, 0.0)
    fast = threshold_cd(
        intensity, 1.0, resist, mask.meta["grid_nm"], mask.meta["feature_type"],
        pitch_nm=mask.meta["pitch_nm"], periodic=mask.meta["periodic"],
    )
    developed = litho.simulate(mask, cfg.optical, resist, 1.0, 0.0)
    assert abs(fast.cd_nm - developed["cd_nm"]) < 0.1


def test_cd_increases_as_dose_decreases(setup):
    cfg, mask, resist, _ = setup
    doses = np.array([0.92, 0.96, 1.00, 1.04, 1.08])
    cds = np.array(
        [litho.simulate(mask, cfg.optical, resist, d, 0.0)["cd_nm"] for d in doses]
    )
    assert np.all(np.isfinite(cds))
    assert np.all(np.diff(cds) < 0), cds
    assert np.all(np.diff(cds) < -1.0), "expected several nm of CD change per 4% dose"


def test_cd_dose_slope_matches_finite_difference(setup):
    cfg, mask, resist, _ = setup
    d0 = 1.0
    h1 = 0.01
    cdp = litho.simulate(mask, cfg.optical, resist, d0 + h1, 0.0)["cd_nm"]
    cdm = litho.simulate(mask, cfg.optical, resist, d0 - h1, 0.0)["cd_nm"]
    slope_h1 = (cdp - cdm) / (np.log(1 + h1) - np.log(1 - h1))
    h2 = 0.002
    cdp2 = litho.simulate(mask, cfg.optical, resist, d0 + h2, 0.0)["cd_nm"]
    cdm2 = litho.simulate(mask, cfg.optical, resist, d0 - h2, 0.0)["cd_nm"]
    slope_h2 = (cdp2 - cdm2) / (np.log(1 + h2) - np.log(1 - h2))
    assert abs(slope_h1 - slope_h2) / abs(slope_h2) < 0.01

    # Constant-threshold relation dCD/dlnE = -2 CD / NILS at the nominal point.
    sim = litho.simulate(mask, cfg.optical, resist, d0, 0.0)
    nils_slope = -2.0 * sim["cd_nm"] / sim["nils"]
    assert abs(slope_h2 - nils_slope) / abs(nils_slope) < 0.08, (
        slope_h2,
        nils_slope,
    )


def test_nils_positive_and_decreases_with_defocus(setup):
    cfg, mask, resist, _ = setup
    nils = [
        litho.simulate(mask, cfg.optical, resist, 1.0, z)["nils"]
        for z in (0.0, 40.0, 80.0)
    ]
    assert all(np.isfinite(nils))
    assert all(n > 0 for n in nils)
    assert nils[0] > nils[1] > nils[2]


def test_subpixel_edge_interpolation():
    n = 101
    x = np.arange(n) - n // 2
    # Symmetric linear tent profile: 0.5 crossing at |x| = 12.3 nm.
    width = 24.6
    profile = 1.0 - np.abs(x) / width
    res = measure_cd(profile, grid_nm=1.0, feature_type="line_space")
    assert res.status == "ok"
    assert abs(res.cd_nm - 2 * 12.3) < 0.05, res


def test_no_print_and_bridge_reason_codes(setup):
    cfg, mask, resist, _ = setup
    high = replace(resist, threshold=0.9)
    no_print = litho.simulate(mask, cfg.optical, high, 1.0, 0.0)
    assert np.isnan(no_print["cd_nm"])
    assert no_print["status"] in ("no_print", "bridge")

    bridge = litho.simulate(mask, cfg.optical, resist, 0.70, 0.0)
    assert np.isnan(bridge["cd_nm"])
    assert bridge["status"] == "bridge"
