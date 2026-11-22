#!/usr/bin/env python
"""One-command reproducible pipeline.

    python scripts/run_all.py                 # full run
    python scripts/run_all.py --quick         # fast smoke run
    python scripts/run_all.py --outdir results --figdir figures

Runs calibration -> FEMs -> process windows -> Monte-Carlo yield/Sobol ->
differentiable optimisation -> figures -> results/summary.{json,md}.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from litho.calibrate import calibrate_threshold  # noqa: E402
from litho.config import load_config  # noqa: E402
from litho.experiments import (  # noqa: E402
    build_fem,
    fem_filename,
    fem_metrics,
    metrics_for_json,
    opt_fem_filename,
    write_process_windows_csv,
    yield_filename,
)
from litho.optimize import optimize_pattern, verify_gradients  # noqa: E402
from litho.patterns import DEFAULT_PATTERNS, get_pattern  # noqa: E402
from litho.plots import make_all_figures  # noqa: E402
from litho.utils import (  # noqa: E402
    jsonable,
    set_global_seed,
    versions,
    write_json,
)
from litho.yield_model import (  # noqa: E402
    monte_carlo_yield,
    sensitivity,
    summary_row,
    write_summary_csv,
    yield_vs_parameter,
)


def _fmt(v, nd=3):
    try:
        v = float(v)
    except Exception:
        return str(v)
    if not np.isfinite(v):
        return "n/a"
    return f"{v:.{nd}f}"


def _calibration(
    cfg, outdir: Path, patterns, seed: int
) -> dict:
    out = {}
    for name in patterns:
        spec = get_pattern(name)
        mask = spec.build()
        cal = calibrate_threshold(
            mask, cfg.optical, cfg.resist, spec.target_cd_nm,
            dose=cfg.resist.dose_nominal, focus_nm=0.0,
        )
        cal["build"] = spec.builder
        cal["builder_kwargs"] = spec.builder_kwargs
        cal["psm"] = spec.psm
        out[name] = cal
        print(
            f"  {name:22s} threshold={cal['threshold']:.8f}  "
            f"CD={cal['cd_develop_nm']:.5f} nm  "
            f"error={cal['roundtrip_error_nm']:+.2e} nm"
        )
    payload = {
        "config": str(cfg),
        "reference_pattern": "dense_45nm" if "dense_45nm" in out else patterns[0],
        "calibrated_threshold": out.get("dense_45nm", next(iter(out.values())))["threshold"],
        "patterns": out,
        "resist_base": cfg.resist.to_dict(),
        "optical": cfg.optical.to_dict(),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "versions": versions(),
        "seed": int(seed),
    }
    write_json(outdir / "calibration.json", payload)
    return payload


def _yield_stage(
    cfg,
    outdir: Path,
    fems: dict,
    *,
    samples: dict,
    verification_max: dict,
    seed: int,
    budget_samples: int,
    quick: bool,
) -> tuple[dict, dict, dict]:
    yields = {}
    sensitivities = {}
    budgets = {}
    summary_rows = []
    for name, fem in fems.items():
        n = int(samples[name])
        vmax = int(verification_max[name])
        keep = name == "dense_45nm"
        t0 = time.perf_counter()
        mc = monte_carlo_yield(
            fem,
            _sigmas(cfg),
            n_samples=n,
            seed=seed,
            verification_fraction=0.02,
            verification_max=vmax,
            return_samples=keep,
        )
        sens = sensitivity(fem, _sigmas(cfg), seed=seed, sobol_n=262_144)
        b = {}
        for key in ("dose_pct", "focus_nm", "mask_cd_nm", "threshold_pct"):
            b[key] = yield_vs_parameter(
                fem,
                _sigmas(cfg),
                parameter=key,
                n_samples=budget_samples,
                seed=seed,
                target_yield=0.997,
                others_zero=True,
            )
        yields[name] = mc
        sensitivities[name] = sens
        budgets[name] = b
        summary_rows.append(summary_row(mc, sens, b))
        print(
            f"  {name:22s} yield={mc['yield'] * 100:8.4f}%  "
            f"CD={_fmt(mc['cd_mean_nm'])}±{_fmt(mc['cd_sigma_nm'])} nm  "
            f"verify RMS={_fmt(mc['verification'].get('interp_rms_error_nm'), 4)} nm  "
            f"Sobol: {sens['ranked_sources'][0]} > {sens['ranked_sources'][1]}  "
            f"({time.perf_counter() - t0:.1f} s)"
        )
    write_summary_csv(summary_rows, str(outdir / "yield_summary.csv"))
    for name, mc in yields.items():
        clean = dict(mc)
        clean.pop("cd_samples_nm", None)
        write_json(outdir / yield_filename(name), {
            "pattern": name,
            "monte_carlo": clean,
            "sensitivity": sensitivities[name],
            "budgets": budgets[name],
        })
    return yields, sensitivities, budgets


def _sigmas(cfg) -> dict:
    p = cfg.process
    return {
        "dose_pct": p.dose_3sigma_pct,
        "focus_nm": p.focus_3sigma_nm,
        "mask_cd_nm": p.mask_cd_3sigma_nm,
        "threshold_pct": p.threshold_3sigma_pct,
        "topography_nm": p.topography_nm,
        "tilt_nm_per_mm": p.tilt_nm_per_mm,
    }


def _summary_md(summary: dict, path: Path) -> None:
    s = summary
    lines = []
    lines.append("# LithoProcessWindow run summary\n")
    lines.append(
        f"- Generated: `{s['generated_utc']}`\n"
        f"- Mode: **{'quick' if s['quick'] else 'full'}**\n"
        f"- Command: `{s['command']}`\n"
        f"- Seed: `{s['seed']}`\n"
        f"- Total runtime: **{s['runtime_s']:.1f} s**\n"
        f"- Versions: numpy {s['versions']['numpy']}, scipy {s['versions']['scipy']}, "
        f"torch {s['versions']['torch']}, matplotlib {s['versions']['matplotlib']}\n"
    )
    lines.append("\n## Calibration\n")
    lines.append("| pattern | target CD (nm) | calibrated threshold | CD round-trip (nm) |")
    lines.append("|---|---:|---:|---:|")
    for name, c in s["calibration"]["patterns"].items():
        lines.append(
            f"| {name} | {c['target_cd_nm']:.1f} | {c['threshold']:.8f} | "
            f"{c['roundtrip_error_nm']:+.2e} |"
        )
    lines.append("\n## Process windows\n")
    lines.append(
        "| pattern | target CD (nm) | DOF @5% EL (nm) | EL @100 nm DOF (%) | "
        "rect EL x DOF | rect area (% nm) | ellipse area (% nm) | MEEF | NILS |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, m in s["patterns"].items():
        lines.append(
            f"| {name} | {m['target_cd_nm']:.1f} | {_fmt(m['dof_at_5pct_el_nm'], 1)} | "
            f"{_fmt(m['el_at_100nm_dof_pct'], 2)} | {_fmt(m['rect_el_pct'], 2)}% x "
            f"{_fmt(m['rect_dof_nm'], 1)} nm | {_fmt(m['rect_area_pct_nm'], 1)} | "
            f"{_fmt(m['ellipse_area_pct_nm'], 1)} | {_fmt(m['meef'], 3)} | "
            f"{_fmt(m['nils_center'], 3)} |"
        )
    lines.append("\n## Monte-Carlo yield\n")
    lines.append(
        "| pattern | samples | yield (%) | CD mean ± sigma (nm) | CD 3σ range (nm) | "
        "CD small | CD large | no-print | bridge | out-of-range | verify RMS (nm) |"
    )
    lines.append("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, y in s["yields"].items():
        f = y["failure_fractions"]
        lines.append(
            f"| {name} | {y['n_samples']} | {y['yield'] * 100:.4f} | "
            f"{_fmt(y['cd_mean_nm'])} ± {_fmt(y['cd_sigma_nm'])} | "
            f"{_fmt(y['cd_3sigma_low_nm'])}..{_fmt(y['cd_3sigma_high_nm'])} | "
            f"{f['cd_too_small'] * 100:.3f}% | {f['cd_too_large'] * 100:.3f}% | "
            f"{f['no_print'] * 100:.3f}% | {f['bridge'] * 100:.3f}% | "
            f"{f['out_of_range'] * 100:.3f}% | "
            f"{_fmt(y['verification'].get('interp_rms_error_nm'), 4)} |"
        )
    lines.append("\n## Sobol variance contributions\n")
    for name, sens in s["sensitivity"].items():
        lines.append(f"\n**{name}** — rank: `{' > '.join(sens['ranked_sources'])}`\n")
        lines.append("| source | first-order Sobol | OAT CD sigma (nm) |")
        lines.append("|---|---:|---:|")
        for row in sens["ranked_table"]:
            lines.append(
                f"| {row['source']} | {row['sobol_first_order']:.4f} | "
                f"{row['oat_cd_sigma_nm']:.3f} |"
            )
        lines.append(
            f"\nSum of first-order indices: {sens['sobol_sum']:.4f} "
            f"(raw {sens['sobol_sum_raw']:.4f})."
        )
    lines.append("\n## Optimisation before/after\n")
    lines.append(
        "| pattern | setpoint dose / focus | mask bias (nm) | SRAF w/offset (nm) | "
        "DOF@5% (nm) | EL@100 (%) | rect area | MEEF | CD 3σ (nm) | yield (%) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, p in s["optimization"]["patterns"].items():
        d = p["deltas"]
        lines.append(
            f"| {name} | {p['setpoint']['dose']:.4f} / {p['setpoint']['focus_nm']:+.2f} nm | "
            f"{p['mask']['bias_nm']:+.3f} | {p['mask']['sraf_width_nm']:.2f} / "
            f"{p['mask']['sraf_offset_nm']:.1f} | "
            f"{_fmt(d['dof_at_5pct_el_nm']['before'], 1)} → "
            f"{_fmt(d['dof_at_5pct_el_nm']['after'], 1)} | "
            f"{_fmt(d['el_at_100nm_dof_pct']['before'], 2)} → "
            f"{_fmt(d['el_at_100nm_dof_pct']['after'], 2)} | "
            f"{_fmt(d['rect_area_pct_nm']['before'], 1)} → "
            f"{_fmt(d['rect_area_pct_nm']['after'], 1)} | "
            f"{_fmt(d['meef']['before'], 3)} → {_fmt(d['meef']['after'], 3)} | "
            f"{_fmt(d['cd_sigma_nm']['before'], 3)} → {_fmt(d['cd_sigma_nm']['after'], 3)} | "
            f"{d['yield']['before'] * 100:.4f} → {d['yield']['after'] * 100:.4f} |"
        )
    g = s.get("gradient_check") or s.get("optimization", {}).get("gradient_check", {})
    lines.append("\n## Autograd gradient check\n")
    lines.append(
        f"Maximum relative error vs central finite differences: "
        f"**{float(g.get('max_relative_error', float('nan'))):.3e}** "
        f"(loss torch/numpy difference "
        f"{float(g.get('loss_abs_difference', float('nan'))):.3e}).\n"
    )
    lines.append("| parameter | autograd | finite difference | relative error |")
    lines.append("|---|---:|---:|---:|")
    for k in g.get("autograd", {}):
        lines.append(
            f"| {k} | {_fmt(g['autograd'][k], 6)} | "
            f"{_fmt(g['finite_difference'][k], 6)} | {float(g['relative_error'][k]):.3e} |"
        )
    lines.append("\n## Figures\n")
    import os

    for key, p in s.get("figures", {}).items():
        rel = os.path.relpath(p, path.parent)
        lines.append(f"- [{key}]({rel})")
    lines.append("\n## Stage runtimes\n")
    for k, v in s.get("stage_runtimes", {}).items():
        lines.append(f"- {k}: {v:.1f} s")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/arf_immersion.yaml")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--figdir", default="figures")
    ap.add_argument("--patterns", nargs="+", default=list(DEFAULT_PATTERNS))
    ap.add_argument("--skip-figures", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    outdir = Path(args.outdir)
    figdir = Path(args.figdir)
    outdir.mkdir(parents=True, exist_ok=True)
    set_global_seed(args.seed)
    cfg = load_config(args.config)
    quick = bool(args.quick)
    if quick:
        doses = np.linspace(0.90, 1.10, 9)
        focus = np.linspace(-80.0, 80.0, 9)
        offsets = (-2.0, 0.0, 2.0)
        samples = {n: 3000 for n in args.patterns}
        vmax = {n: 0 for n in args.patterns}
        iterations = 40
        budget_samples = 2000
    else:
        doses = np.linspace(0.80, 1.20, 21)
        focus = np.linspace(-120.0, 120.0, 25)
        offsets = (-3.0, 0.0, 3.0)
        samples = {"dense_45nm": 100_000, "semi_isolated_50nm": 100_000,
                   "contact_60nm": 10_000}
        vmax = {"dense_45nm": 2000, "semi_isolated_50nm": 2000,
                "contact_60nm": 200}
        iterations = cfg.optim.iterations
        budget_samples = 5000
    stage = {}
    command = " ".join([Path(sys.argv[0]).name] + sys.argv[1:])

    print("[1/6] calibration")
    t0 = time.perf_counter()
    cal = _calibration(cfg, outdir, args.patterns, args.seed)
    stage["calibration"] = time.perf_counter() - t0

    print("[2/6] focus-exposure matrices")
    t0 = time.perf_counter()
    fems = {}
    metrics = {}
    for name in args.patterns:
        fem = build_fem(
            name,
            cfg,
            doses,
            focus,
            calibration_path=outdir / "calibration.json",
            process=cfg.process,
            n_jobs=1,
            mask_cd_offsets=offsets,
        )
        fems[name] = fem
        fem.save(outdir / fem_filename(name))
        m = fem_metrics(fem)
        m["fem_file"] = str(outdir / fem_filename(name))
        metrics[name] = m
        write_json(outdir / f"window_{name}.json", metrics_for_json(m))
        print(
            f"  {name:22s} {doses.size}x{focus.size}  "
            f"threshold={fem.meta['calibrated_threshold']:.6f}  "
            f"runtime={fem.meta['runtime_s']:.2f} s"
        )
    write_process_windows_csv(metrics.values(), outdir / "process_windows.csv")
    stage["fem"] = time.perf_counter() - t0

    print("[3/6] Monte-Carlo yield and Sobol sensitivity")
    t0 = time.perf_counter()
    yields, sensitivities, budgets = _yield_stage(
        cfg, outdir, fems,
        samples=samples,
        verification_max=vmax,
        seed=args.seed,
        budget_samples=budget_samples,
        quick=quick,
    )
    stage["yield"] = time.perf_counter() - t0

    print("[4/6] differentiable optimisation")
    t0 = time.perf_counter()
    opt_report = {
        "config": args.config,
        "seed": args.seed,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "patterns": {},
        "versions": versions(),
    }
    for name in args.patterns:
        baseline_yield = dict(yields[name])
        baseline_yield.pop("cd_samples_nm", None)
        res = optimize_pattern(
            name,
            cfg,
            baseline_fem=fems[name],
            baseline_yield=baseline_yield,
            doses=doses,
            focus=focus,
            seed=args.seed,
            iterations=iterations,
            n_samples_yield=baseline_yield.get("n_samples"),
            verification_fraction=0.0,
            mask_cd_offsets=offsets,
            save_fem=str(outdir / opt_fem_filename(name)),
        )
        res["baseline_fem_file"] = str(outdir / fem_filename(name))
        res["baseline_yield_file"] = str(outdir / yield_filename(name))
        opt_report["patterns"][name] = res
        d = res["deltas"]
        print(
            f"  {name:22s} yield {d['yield']['before'] * 100:.4f}% -> "
            f"{d['yield']['after'] * 100:.4f}%  area "
            f"{_fmt(d['rect_area_pct_nm']['before'], 1)} -> "
            f"{_fmt(d['rect_area_pct_nm']['after'], 1)}  "
            f"(bias {res['mask']['bias_nm']:+.3f} nm, SRAF "
            f"{res['mask']['sraf_width_nm']:.2f} nm)"
        )
    opt_report["gradient_check"] = verify_gradients(cfg=cfg)
    opt_report["runtime_s"] = time.perf_counter() - t0
    stage["optimize"] = time.perf_counter() - t0
    write_json(outdir / "optimization_report.json", opt_report)

    print("[5/6] figures")
    t0 = time.perf_counter()
    figures = {}
    if not args.skip_figures:
        dense_mask = get_pattern("dense_45nm").build()
        dense_resist = type(cfg.resist).from_dict(fems["dense_45nm"].meta["resist"])
        figures = make_all_figures(
            figdir,
            dense_mask=dense_mask,
            optical=cfg.optical,
            resist=dense_resist,
            fems=fems,
            metrics=metrics,
            yields=yields,
            sensitivity=sensitivities,
            optimization_report=opt_report,
            yield_samples=yields.get("dense_45nm", {}).get("cd_samples_nm"),
        )
    stage["figures"] = time.perf_counter() - t0

    print("[6/6] summary")
    for name in args.patterns:
        yields[name].pop("cd_samples_nm", None)
    total = time.perf_counter() - t_start
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "quick": quick,
        "seed": args.seed,
        "runtime_s": total,
        "stage_runtimes": stage,
        "versions": versions(),
        "config": args.config,
        "grids": {
            "doses": doses.tolist(),
            "focus_nm": focus.tolist(),
            "mask_cd_offsets_nm": list(map(float, offsets)),
            "n_doses": int(doses.size),
            "n_focus": int(focus.size),
        },
        "process_sigmas_3sigma": _sigmas(cfg),
        "calibration": jsonable(cal),
        "patterns": {},
        "yields": {},
        "sensitivity": {},
        "yield_budgets": {},
        "optimization": {
            "gradient_check": opt_report["gradient_check"],
            "patterns": {},
            "runtime_s": opt_report["runtime_s"],
        },
        "figures": figures,
    }
    for name, m in metrics.items():
        row = {k: v for k, v in m.items() if k not in ("spec_mask", "el_dof")}
        row["el_dof"] = metrics_for_json(m)["el_dof"]
        summary["patterns"][name] = jsonable(row)
        if name in yields:
            summary["yields"][name] = jsonable(yields[name])
        if name in sensitivities:
            summary["sensitivity"][name] = jsonable(sensitivities[name])
        if name in budgets:
            summary["yield_budgets"][name] = jsonable(budgets[name])
        p = opt_report["patterns"].get(name)
        if p:
            summary["optimization"]["patterns"][name] = jsonable({
                "setpoint": p["setpoint"],
                "mask": p["mask"],
                "deltas": p["deltas"],
                "stage1": {
                    "iterations": p["stage1_setpoint"]["iterations"],
                    "runtime_s": p["stage1_setpoint"]["runtime_s"],
                    "initial_loss": p["stage1_setpoint"]["initial_loss"],
                    "final_loss": p["stage1_setpoint"]["final_loss"],
                    "optimizer": p["stage1_setpoint"]["optimizer"],
                },
                "stage2": {
                    "iterations": p["stage2_mask"]["iterations"],
                    "runtime_s": p["stage2_mask"]["runtime_s"],
                    "initial_loss": p["stage2_mask"]["initial_loss"],
                    "final_loss": p["stage2_mask"]["final_loss"],
                    "optimizer": p["stage2_mask"]["optimizer"],
                },
                "runtime_s": p["runtime_s"],
                "fem_optimized_file": p["fem_optimized_file"],
            })
    summary["gradient_check"] = summary["optimization"]["gradient_check"]
    write_json(outdir / "summary.json", summary)
    _summary_md(summary, outdir / "summary.md")
    print(
        f"\nDONE in {total:.1f} s  ({'quick' if quick else 'full'})  -> "
        f"{outdir / 'summary.json'}, {outdir / 'summary.md'}"
    )
    print("stage runtimes:", {k: round(v, 1) for k, v in stage.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
