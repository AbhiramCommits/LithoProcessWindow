#!/usr/bin/env python
"""Calibrate the resist threshold so the nominal CD equals each target.

Run:
    python scripts/calibrate_threshold.py --config configs/arf_immersion.yaml

Writes results/calibration.json.  The reference dense line-space solution is
also stored under the top-level ``calibrated_threshold`` key.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from litho.calibrate import calibrate_threshold  # noqa: E402
from litho.config import load_config  # noqa: E402
from litho.patterns import DEFAULT_PATTERNS, get_pattern  # noqa: E402
from litho.utils import Timer, versions, write_json  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/arf_immersion.yaml")
    ap.add_argument("--pattern", action="append", default=None,
                    help="pattern name (repeatable); default: all")
    ap.add_argument("--out", default="results/calibration.json")
    ap.add_argument("--reference", default="dense_45nm")
    args = ap.parse_args()

    cfg = load_config(args.config)
    names = args.pattern or list(DEFAULT_PATTERNS)
    out = {}
    timer = Timer()
    for name in names:
        spec = get_pattern(name)
        mask = spec.build()
        t0 = Timer()
        cal = calibrate_threshold(
            mask,
            cfg.optical,
            cfg.resist,
            spec.target_cd_nm,
            dose=cfg.resist.dose_nominal,
            focus_nm=0.0,
        )
        cal["build"] = spec.builder
        cal["builder_kwargs"] = spec.builder_kwargs
        cal["psm"] = spec.psm
        cal["runtime_s"] = t0.elapsed
        out[name] = cal
        print(
            f"{name:20s} threshold={cal['threshold']:.8f}  "
            f"CD={cal['cd_develop_nm']:.6f} nm  "
            f"error={cal['roundtrip_error_nm']:+.2e} nm  "
            f"fast-path diff={cal['fast_path_error_nm']:+.2e} nm"
        )
    if args.reference not in out:
        raise SystemExit(f"reference pattern {args.reference!r} was not calibrated")
    payload = {
        "config": str(args.config),
        "reference_pattern": args.reference,
        "calibrated_threshold": out[args.reference]["threshold"],
        "patterns": out,
        "resist_base": cfg.resist.to_dict(),
        "optical": cfg.optical.to_dict(),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "versions": versions(),
        "runtime_s": timer.elapsed,
    }
    write_json(args.out, payload)
    print(f"wrote {args.out}  total {timer.elapsed:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
