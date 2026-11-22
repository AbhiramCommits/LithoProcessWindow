#!/usr/bin/env python
"""Report the measured value of every physics/numerics validation check.

Run: python scripts/validate.py
Writes results/validation.json and prints the table used in the README.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from litho.config import load_config  # noqa: E402
from litho.imaging import (  # noqa: E402
    abbe_image,
    image_contrast,
    tcc_image,
)
from litho.masks import Mask, line_space  # noqa: E402
from litho.metrology import measure_cd  # noqa: E402
from litho.patterns import build_pattern  # noqa: E402
from litho.utils import versions, write_json  # noqa: E402
from litho.window import FEM, bossung_curves  # noqa: E402


def main() -> int:
    cfg = load_config("configs/arf_immersion.yaml")
    dense = build_pattern("dense_45nm")
    out = {"versions": versions(), "config": "configs/arf_immersion.yaml"}

    # 1. energy conservation
    open1 = Mask(np.ones(704), {"grid_nm": 1.0})
    open2 = Mask(np.ones((240, 240)), {"grid_nm": 1.0})
    energy = {}
    for z in (0.0, 40.0, 80.0):
        d1 = float(np.max(np.abs(abbe_image(open1, cfg.optical, z) - 1.0)))
        d2 = float(np.max(np.abs(abbe_image(open2, cfg.optical, z) - 1.0)))
        energy[str(z)] = {"max_abs_deviation_1d": d1, "max_abs_deviation_2d": d2}
    out["energy_conservation"] = {
        "tolerance": 0.01,
        "measured": energy,
        "max_deviation": max(
            v["max_abs_deviation_1d"] for v in energy.values()
        ),
    }

    # 2. Abbe vs TCC and kernel convergence
    i_abbe = abbe_image(dense, cfg.optical, 0.0)
    tcc = {}
    for nk in (1, 2, 20):
        it = tcc_image(dense, cfg.optical, 0.0, n_kernels=nk)
        tcc[str(nk)] = {
            "relative_rms": float(
                np.sqrt(np.mean((i_abbe - it) ** 2)) / np.sqrt(np.mean(i_abbe**2))
            ),
            "max_abs_difference": float(np.max(np.abs(i_abbe - it))),
        }
    out["abbe_vs_tcc"] = {"tolerance_relative_rms": 0.01, "kernels": tcc}

    # 3. defocus contrast
    contrast = {}
    for z in (0.0, 40.0, 80.0, 120.0):
        contrast[str(z)] = float(image_contrast(abbe_image(dense, cfg.optical, z), dense.meta))
    out["defocus_contrast"] = {
        "values": contrast,
        "monotonic_decreasing": all(
            contrast[str(a)] > contrast[str(b)]
            for a, b in zip((0.0, 40.0, 80.0), (40.0, 80.0, 120.0))
        ),
    }

    # 4. k1 resolution trend
    k1 = {}
    for p in (180.0, 110.0, 88.0, 75.0, 60.0):
        m = line_space(p, p / 2, 1.0, 8)
        k1[str(p)] = {
            "k1": float(p * cfg.optical.NA / (2 * cfg.optical.wavelength_nm)),
            "contrast": float(image_contrast(abbe_image(m, cfg.optical, 0.0), m.meta)),
        }
    out["k1_resolution"] = k1

    # 5. Bossung shape from the committed FEM
    fem = FEM.load("results/fem_dense45.npz")
    bc = bossung_curves(fem, degree=2)
    i = int(np.argmin(np.abs(fem.doses - 1.0)))
    cd = fem.cd[i]
    j0 = int(np.argmin(np.abs(fem.focus)))
    out["bossung"] = {
        "curvature_nm_per_nm2": float(bc["curvature_at_best_focus_nm_per_nm2"][i]),
        "r2": float(bc["r2"][i]),
        "cd_best_focus_nm": float(cd[j0]),
        "cd_at_minus_120_nm": float(cd[0]),
        "cd_at_plus_120_nm": float(cd[-1]),
        "smile_margin_nm": float(min(cd[0], cd[-1]) - cd[j0]),
    }

    # 6. calibration round-trip
    cal = json.load(open("results/calibration.json"))
    out["calibration"] = {
        "tolerance_nm": 0.1,
        "patterns": {
            k: {
                "threshold": v["threshold"],
                "roundtrip_error_nm": v["roundtrip_error_nm"],
                "fast_path_error_nm": v["fast_path_error_nm"],
            }
            for k, v in cal["patterns"].items()
        },
    }

    # 7. dose sensitivity FD and NILS relation
    import litho

    resist = replace(cfg.resist, threshold=cal["patterns"]["dense_45nm"]["threshold"])
    slopes = {}
    for h in (0.01, 0.002):
        cp = litho.simulate(dense, cfg.optical, resist, 1 + h, 0.0)["cd_nm"]
        cm = litho.simulate(dense, cfg.optical, resist, 1 - h, 0.0)["cd_nm"]
        slopes[str(h)] = float((cp - cm) / (np.log(1 + h) - np.log(1 - h)))
    sim = litho.simulate(dense, cfg.optical, resist, 1.0, 0.0)
    analytic = float(-2.0 * sim["cd_nm"] / sim["nils"])
    out["dose_sensitivity"] = {
        "fd_1pct": slopes["0.01"],
        "fd_0p2pct": slopes["0.002"],
        "fd_convergence_relative": abs(slopes["0.01"] - slopes["0.002"]) / abs(slopes["0.002"]),
        "nils_relation": analytic,
        "nils_relation_relative_error": abs(slopes["0.002"] - analytic) / abs(analytic),
        "tolerance_fd": 0.01,
        "tolerance_nils": 0.08,
    }

    # 8. sub-pixel metrology
    n = 101
    x = np.arange(n) - n // 2
    prof = 1.0 - np.abs(x) / 24.6
    r = measure_cd(prof, 1.0, "line_space")
    out["subpixel_metrology"] = {
        "expected_cd_nm": 24.6,
        "measured_cd_nm": r.cd_nm,
        "error_nm": abs(r.cd_nm - 24.6),
        "tolerance_nm": 0.05,
    }

    # 9. interpolation and gradient from the full run
    summary = json.load(open("results/summary.json"))
    out["interpolation"] = {
        name: {
            "n_verified": y["verification"].get("n_verified"),
            "rms_error_nm": y["verification"].get("interp_rms_error_nm"),
            "max_error_nm": y["verification"].get("interp_max_error_nm"),
            "tolerance_rms_nm": 1.0,
            "tolerance_max_nm": 5.0,
        }
        for name, y in summary["yields"].items()
    }
    g = summary["gradient_check"]
    out["gradient_check"] = {
        "tolerance": 0.01,
        "max_relative_error": g["max_relative_error"],
        "loss_abs_difference": g["loss_abs_difference"],
        "relative_error": g["relative_error"],
    }
    write_json("results/validation.json", out)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
