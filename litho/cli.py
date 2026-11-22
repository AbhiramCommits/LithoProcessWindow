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
import time
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .config import load_config
from .experiments import (
    build_fem,
    fem_filename,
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
        mask_cd_offsets=(
            [float(v) for v in args.mask_offsets.replace(" ", ",").split(",") if v]
            if args.mask_offsets
            else None
        ),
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


def _yield(args: argparse.Namespace) -> int:
    from .config import ProcessConfig
    from .utils import jsonable, write_json
    from .yield_model import (
        monte_carlo_yield,
        sensitivity,
        summary_row,
        write_summary_csv,
        yield_vs_parameter,
    )

    fem = FEM.load(args.fem)
    proc = ProcessConfig.from_dict(fem.meta.get("process", {}))
    sigmas = {
        "dose_pct": args.dose_3sigma if args.dose_3sigma is not None else proc.dose_3sigma_pct,
        "focus_nm": args.focus_3sigma if args.focus_3sigma is not None else proc.focus_3sigma_nm,
        "mask_cd_nm": args.mask_3sigma if args.mask_3sigma is not None else proc.mask_cd_3sigma_nm,
        "threshold_pct": args.threshold_3sigma if args.threshold_3sigma is not None
        else proc.threshold_3sigma_pct,
        "topography_nm": proc.topography_nm,
        "tilt_nm_per_mm": proc.tilt_nm_per_mm,
    }
    t0 = time.perf_counter()
    mc = monte_carlo_yield(
        fem,
        sigmas,
        n_samples=args.samples,
        seed=args.seed,
        verification_fraction=args.verification_fraction,
        verification_max=args.verification_max,
    )
    print(
        f"{mc['pattern']}: yield={mc['yield']:.6f} "
        f"({mc['yield_loss_total'] * 100:.4f}% loss), "
        f"CD={mc['cd_mean_nm']:.3f} +/- {mc['cd_sigma_nm']:.3f} nm "
        f"(3s {mc['cd_3sigma_low_nm']:.3f}..{mc['cd_3sigma_high_nm']:.3f}), "
        f"verify RMS={mc['verification'].get('interp_rms_error_nm'):.4f} nm "
        f"on {mc['verification'].get('n_verified')} samples"
    )
    sens = sensitivity(
        fem,
        sigmas,
        n_samples=args.sensitivity_samples,
        sobol_n=args.sobol_samples,
        seed=args.seed,
    )
    print(f"  Sobol ranking: {sens['ranked_sources']}")
    budgets = {}
    if not args.skip_budget:
        for key in ("dose_pct", "focus_nm", "mask_cd_nm", "threshold_pct"):
            budgets[key] = yield_vs_parameter(
                fem,
                sigmas,
                parameter=key,
                n_samples=args.budget_samples,
                seed=args.seed,
                target_yield=args.target_yield,
                others_zero=(args.budget_mode == "zero"),
            )
            b = budgets[key]["budget_3sigma"]
            print(
                f"  budget {key:14s}: 3s={b:.4f} "
                f"({budgets[key]['budget_status']}) for {args.target_yield:.4%} yield"
            )
    payload = {
        "pattern": mc["pattern"],
        "fem_file": str(args.fem),
        "monte_carlo": mc,
        "sensitivity": sens,
        "budgets": budgets,
        "runtime_s": time.perf_counter() - t0,
    }
    from .experiments import yield_filename

    out = Path(args.out) if args.out else Path("results") / yield_filename(mc["pattern"])
    write_json(out, payload)
    row = summary_row(mc, sens, budgets)
    write_summary_csv([row], args.summary)
    print(f"wrote {out} and {args.summary}")
    return 0


def _optimize(args: argparse.Namespace) -> int:
    from .config import load_config as _load
    from .experiments import (
        fem_filename,
        fem_metrics,
        opt_fem_filename,
        yield_filename,
    )
    from .optimize import optimize_pattern, verify_gradients
    from .utils import read_json, versions, write_json
    from .window import FEM

    cfg = _load(args.config)
    patterns = args.patterns or list(PATTERNS)
    if args.quick:
        iterations = args.iterations if args.iterations is not None else 40
        samples = args.samples if args.samples is not None else 5000
        verify_frac = 0.0
    else:
        iterations = args.iterations
        samples = args.samples
        verify_frac = args.verification_fraction
    report = {
        "config": str(args.config),
        "seed": int(args.seed),
        "patterns": {},
        "versions": versions(),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    t_all = time.perf_counter()
    for name in patterns:
        fem_path = Path(args.fem_dir) / fem_filename(name)
        if fem_path.exists():
            baseline_fem = FEM.load(fem_path)
        else:
            from .experiments import build_fem

            baseline_fem = build_fem(name, cfg, np.linspace(0.8, 1.2, 21),
                                     np.linspace(-120, 120, 25))
        ypath = Path(args.yield_dir) / yield_filename(name)
        baseline_yield = None
        if ypath.exists():
            data = read_json(ypath)
            baseline_yield = data.get("monte_carlo", data)
        opt_fem_path = Path(args.results_dir) / opt_fem_filename(name)
        t0 = time.perf_counter()
        res = optimize_pattern(
            name,
            cfg,
            baseline_fem=baseline_fem,
            baseline_yield=baseline_yield,
            seed=args.seed,
            iterations=iterations,
            n_samples_yield=samples,
            verification_fraction=verify_frac,
            save_fem=str(opt_fem_path),
        )
        res["runtime_s"] = time.perf_counter() - t0
        res["baseline_fem_file"] = str(fem_path)
        res["baseline_yield_file"] = str(ypath) if ypath.exists() else None
        report["patterns"][name] = res
        d = res["deltas"]
        print(
            f"{name:22s} yield {d['yield']['before']:.5f} -> {d['yield']['after']:.5f}  "
            f"DOF5 {_fmt(d['dof_at_5pct_el_nm']['before'], 1)} -> "
            f"{_fmt(d['dof_at_5pct_el_nm']['after'], 1)} nm  "
            f"area {_fmt(d['rect_area_pct_nm']['before'], 1)} -> "
            f"{_fmt(d['rect_area_pct_nm']['after'], 1)}  "
            f"MEEF {_fmt(d['meef']['before'], 3)} -> {_fmt(d['meef']['after'], 3)}  "
            f"({res['runtime_s']:.1f} s)"
        )
    if not args.skip_gradient:
        try:
            report["gradient_check"] = verify_gradients()
        except Exception as exc:  # pragma: no cover
            report["gradient_check"] = {"error": str(exc)}
    report["runtime_s"] = time.perf_counter() - t_all
    write_json(args.out, report)
    print(f"wrote {args.out}  total {report['runtime_s']:.2f} s")
    return 0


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
    p.add_argument("--mask-offsets", default="-3,0,3",
                   help="mask-CD offsets (nm) for the 3-D yield table; empty to skip")
    p.set_defaults(func=_fem)

    p = sub.add_parser("window", help="extract process-window metrics from a FEM")
    p.add_argument("--fem", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--no-ellipse", action="store_true")
    p.set_defaults(func=_window)

    p = sub.add_parser("yield", help="Monte-Carlo yield and Sobol sensitivity")
    p.add_argument("--fem", required=True)
    p.add_argument("--samples", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--verification-fraction", type=float, default=0.02)
    p.add_argument("--verification-max", type=int, default=2000)
    p.add_argument("--sensitivity-samples", type=int, default=50_000)
    p.add_argument("--sobol-samples", type=int, default=262_144)
    p.add_argument("--budget-samples", type=int, default=20_000)
    p.add_argument("--target-yield", type=float, default=0.997)
    p.add_argument("--budget-mode", choices=["zero", "nominal"], default="zero",
                   help="other noise sources at zero (single-source budget) or nominal")
    p.add_argument("--skip-budget", action="store_true")
    p.add_argument("--dose-3sigma", type=float, default=None)
    p.add_argument("--focus-3sigma", type=float, default=None)
    p.add_argument("--mask-3sigma", type=float, default=None)
    p.add_argument("--threshold-3sigma", type=float, default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--summary", default="results/yield_summary.csv")
    p.set_defaults(func=_yield)

    p = sub.add_parser("optimize", help="differentiable setpoint/mask optimisation")
    p.add_argument("--config", default="configs/arf_immersion.yaml")
    p.add_argument("--patterns", nargs="+", default=None)
    p.add_argument("--fem-dir", default="results")
    p.add_argument("--yield-dir", default="results")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--out", default="results/optimization_report.json")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--iterations", type=int, default=None)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--verification-fraction", type=float, default=0.0)
    p.add_argument("--skip-gradient", action="store_true")
    p.add_argument("--quick", action="store_true")
    p.set_defaults(func=_optimize)

    p = sub.add_parser("report", help="write process_windows.csv from FEM files")
    p.add_argument("--fems", nargs="+",
                   default=[f"results/{f}" for f in (fem_filename(n) for n in DEFAULT_PATTERNS)])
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
