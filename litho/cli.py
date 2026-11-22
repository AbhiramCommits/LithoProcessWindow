"""Command-line interface for LithoProcessWindow.

Examples
--------
python -m litho.cli fem --config configs/arf_immersion.yaml \
    --pattern dense_45nm --dose 0.8:1.2:21 --focus -120:120:25 \
    --out results/fem_dense45.npz

python -m litho.cli window --fem results/fem_dense45.npz \
    --out results/window_dense45.json

python -m litho.cli report --fems results/fem_dense45.npz \
    results/fem_semi_isolated_50nm.npz results/fem_contact_60nm.npz \
    --out results/process_windows.csv
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .config import load_config
from .experiments import (
    build_fem,
    fem_metrics,
    metrics_for_json,
    write_process_windows_csv,
)
from .patterns import DEFAULT_PATTERNS, PATTERNS
from .utils import write_json
from .window import FEM


def parse_range(text: str) -> np.ndarray:
    """Parse ``start:stop:num`` (inclusive linspace) or comma-separated values."""
    text = str(text).strip()
    if ":" in text:
        parts = text.split(":")
        if len(parts) != 3:
            raise argparse.ArgumentTypeError("range must be start:stop:num")
        start, stop, num = (float(p) for p in parts)
        if int(num) < 1:
            raise argparse.ArgumentTypeError("number of points must be >= 1")
        return np.linspace(start, stop, int(num))
    vals = [float(v) for v in text.replace(" ", ",").split(",") if v]
    if not vals:
        raise argparse.ArgumentTypeError("empty value list")
    return np.asarray(vals, dtype=float)


def _fem(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    doses = parse_range(args.dose)
    focus = parse_range(args.focus)
    fem = build_fem(
        args.pattern,
        cfg,
        doses,
        focus,
        threshold=args.threshold,
        calibration_path=args.calibration,
        process=cfg.process,
        n_jobs=args.n_jobs,
        model=args.model,
        psm=args.psm,
    )
    out = Path(args.out) if args.out else Path("results") / f"fem_{args.pattern}.npz"
    fem.save(out)
    i = int(np.argmin(np.abs(fem.doses - fem.meta.get("nominal_dose", 1.0))))
    j = int(np.argmin(np.abs(fem.focus - fem.meta.get("nominal_focus_nm", 0.0))))
    print(
        f"{args.pattern}: {fem.doses.size} doses x {fem.focus.size} focus, "
        f"threshold={fem.meta.get('calibrated_threshold'):.8f} "
        f"({fem.meta.get('threshold_source')}), "
        f"CD(nominal)={fem.cd[i, j]:.4f} nm, "
        f"NILS={fem.nils[i, j]:.3f}, "
        f"finite={np.isfinite(fem.cd).mean() * 100:.1f}%, "
        f"fem runtime={fem.meta.get('runtime_s', float('nan')):.2f} s"
    )
    print(f"wrote {out}")
    return 0


def _window(args: argparse.Namespace) -> int:
    fem = FEM.load(args.fem)
    metrics = fem_metrics(fem, compute_ellipse=not args.no_ellipse)
    payload = metrics_for_json(metrics)
    payload["fem_file"] = str(args.fem)
    if args.out:
        write_json(args.out, payload)
    print(
        f"{metrics['pattern']}: target={metrics['target_cd_nm']} nm, "
        f"tol={metrics['cd_tolerance_pct']}%, "
        f"DOF@5%EL={_fmt(metrics['dof_at_5pct_el_nm'])} nm, "
        f"EL@100nm={_fmt(metrics['el_at_100nm_dof_pct'])} %, "
        f"rect={_fmt(metrics['rect_el_pct'])}% x "
        f"{_fmt(metrics['rect_dof_nm'])} nm "
        f"(area {_fmt(metrics['rect_area_pct_nm'])}), "
        f"ellipse area {_fmt(metrics['ellipse_area_pct_nm'])}, "
        f"MEEF={_fmt(metrics['meef'])}, NILS={_fmt(metrics['nils_center'])}"
    )
    if args.out:
        print(f"wrote {args.out}")
    return 0


def _fmt(v, nd=3) -> str:
    try:
        v = float(v)
    except Exception:
        return str(v)
    if not np.isfinite(v):
        return "nan"
    return f"{v:.{nd}f}"


def _report(args: argparse.Namespace) -> int:
    paths: list[str] = []
    for p in args.fems:
        paths.extend(sorted(glob.glob(p)))
    if not paths:
        raise SystemExit("no FEM files matched")
    rows = []
    detailed = []
    for p in paths:
        fem = FEM.load(p)
        m = fem_metrics(fem, compute_ellipse=not args.no_ellipse)
        m["fem_file"] = str(p)
        rows.append(m)
        detailed.append(metrics_for_json(m))
    out_csv = Path(args.out)
    write_process_windows_csv(rows, out_csv)
    if args.json:
        write_json(args.json, {"patterns": detailed})
    print(f"wrote {out_csv} ({len(rows)} patterns)")
    if args.json:
        print(f"wrote {args.json}")
    print(
        f"{'pattern':22s} {'thresh':>9s} {'DOF@5%':>8s} {'EL@100':>8s} "
        f"{'rect area':>10s} {'ell area':>9s} {'MEEF':>7s} {'NILS':>7s}"
    )
    for r in rows:
        print(
            f"{str(r['pattern'])[:22]:22s} {_fmt(r['calibrated_threshold'], 5):>9s} "
            f"{_fmt(r['dof_at_5pct_el_nm'], 1):>8s} "
            f"{_fmt(r['el_at_100nm_dof_pct'], 2):>8s} "
            f"{_fmt(r['rect_area_pct_nm'], 1):>10s} "
            f"{_fmt(r['ellipse_area_pct_nm'], 1):>9s} "
            f"{_fmt(r['meef'], 3):>7s} {_fmt(r['nils_center'], 3):>7s}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m litho.cli",
        description="Scalar lithography process-window simulator",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fem", help="build a focus-exposure matrix")
    p.add_argument("--config", default="configs/arf_immersion.yaml")
    p.add_argument("--pattern", default="dense_45nm",
                   help=f"one of {sorted(PATTERNS)}")
    p.add_argument("--dose", default="0.8:1.2:21", help="start:stop:num or list")
    p.add_argument("--focus", default="-120:120:25", help="start:stop:num or list")
    p.add_argument("--out", default=None)
    p.add_argument("--calibration", default="results/calibration.json")
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--psm", default=None, choices=[None, "binary", "att"])
    p.add_argument("--model", default="develop", choices=["develop", "threshold"])
    p.add_argument("--n-jobs", type=int, default=1)
    p.set_defaults(func=_fem)

    p = sub.add_parser("window", help="extract process-window metrics from a FEM")
    p.add_argument("--fem", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--no-ellipse", action="store_true")
    p.set_defaults(func=_window)

    p = sub.add_parser("report", help="write process_windows.csv from FEM files")
    p.add_argument("--fems", nargs="+", default=["results/fem_*.npz"])
    p.add_argument("--out", default="results/process_windows.csv")
    p.add_argument("--json", default="results/process_windows.json")
    p.add_argument("--no-ellipse", action="store_true")
    p.set_defaults(func=_report)
    return ap


def _fix_negative_ranges(argv: list[str]) -> list[str]:
    """Allow ``--focus -120:120:25`` (argparse sees -120:... as an option)."""
    out: list[str] = []
    i = 0
    while i < len(argv):
        if (
            argv[i] in ("--focus", "--dose")
            and i + 1 < len(argv)
            and argv[i + 1].startswith("-")
            and ":" in argv[i + 1]
        ):
            out.append(f"{argv[i]}={argv[i + 1]}")
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    raw = list(sys.argv[1:] if argv is None else argv)
    args = ap.parse_args(_fix_negative_ranges(raw))
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
