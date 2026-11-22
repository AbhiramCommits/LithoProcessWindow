#!/usr/bin/env python
"""Build focus-exposure matrices for all patterns and write process_windows.csv.

Run:
    python scripts/build_fems.py --config configs/arf_immersion.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from litho.cli import parse_range  # noqa: E402
from litho.config import load_config  # noqa: E402
from litho.experiments import (  # noqa: E402
    build_fem,
    fem_filename,
    fem_metrics,
    metrics_for_json,
    write_process_windows_csv,
)
from litho.patterns import DEFAULT_PATTERNS, get_pattern  # noqa: E402
from litho.utils import write_json  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/arf_immersion.yaml")
    ap.add_argument("--calibration", default="results/calibration.json")
    ap.add_argument("--patterns", nargs="+", default=list(DEFAULT_PATTERNS))
    ap.add_argument("--dose", default="0.8:1.2:21")
    ap.add_argument("--focus", default="-120:120:25")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--model", default="develop", choices=["develop", "threshold"])
    ap.add_argument("--mask-offsets", default="-3,0,3",
                    help="mask-CD offsets (nm) for the 3-D yield table; empty to skip")
    ap.add_argument("--no-ellipse", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    doses = parse_range(args.dose)
    focus = parse_range(args.focus)
    offsets = (
        [float(v) for v in args.mask_offsets.replace(" ", ",").split(",") if v]
        if args.mask_offsets
        else None
    )
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    rows = []
    for name in args.patterns:
        t0 = time.perf_counter()
        fem = build_fem(
            name,
            cfg,
            doses,
            focus,
            calibration_path=args.calibration,
            process=cfg.process,
            n_jobs=args.n_jobs,
            model=args.model,
            mask_cd_offsets=offsets,
        )
        path = outdir / fem_filename(name)
        fem.save(path)
        metrics = fem_metrics(fem, compute_ellipse=not args.no_ellipse)
        metrics["fem_file"] = str(path)
        rows.append(metrics)
        write_json(outdir / f"window_{name}.json", metrics_for_json(metrics))
        print(
            f"{name:22s} {doses.size:3d} x {focus.size:3d}  "
            f"th={fem.meta['calibrated_threshold']:.6f}  "
            f"runtime={time.perf_counter() - t0:6.2f} s  -> {path}"
        )
    csv_path = outdir / "process_windows.csv"
    write_process_windows_csv(rows, csv_path)
    print(f"wrote {csv_path}  total {time.perf_counter() - t_all:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
