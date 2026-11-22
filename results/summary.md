# LithoProcessWindow run summary

- Generated: `2026-11-22T07:40:32.784093+00:00`
- Mode: **full**
- Command: `run_all.py --config configs/arf_immersion.yaml`
- Seed: `2026`
- Total runtime: **131.5 s**
- Versions: numpy 2.4.6, scipy 1.17.1, torch 2.15.0, matplotlib 3.11.2


## Calibration

| pattern | target CD (nm) | calibrated threshold | CD round-trip (nm) |
|---|---:|---:|---:|
| contact_60nm | 60.0 | 0.15091194 | -3.40e-07 |
| dense_45nm | 45.0 | 0.26672282 | -8.35e-05 |
| semi_isolated_50nm | 50.0 | 0.42995074 | -9.99e-07 |

## Process windows

| pattern | target CD (nm) | DOF @5% EL (nm) | EL @100 nm DOF (%) | rect EL x DOF | rect area (% nm) | ellipse area (% nm) | MEEF | NILS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| contact_60nm | 60.0 | 140.0 | 9.71 | 9.71% x 100.0 nm | 970.9 | 1334.5 | 3.418 | 1.762 |
| dense_45nm | 45.0 | 100.0 | 5.94 | 4.00% x 180.0 nm | 720.0 | 1059.6 | 4.245 | 0.934 |
| semi_isolated_50nm | 50.0 | 80.0 | 2.11 | 10.10% x 60.0 nm | 606.1 | 785.4 | 1.125 | 1.573 |

## Monte-Carlo yield

| pattern | samples | yield (%) | CD mean ± sigma (nm) | CD 3σ range (nm) | CD small | CD large | no-print | bridge | out-of-range | verify RMS (nm) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| contact_60nm | 10000 | 99.3700 | 59.475 ± 2.061 | 53.294..65.657 | 0.610% | 0.020% | 0.000% | 0.000% | 0.000% | 0.1433 |
| dense_45nm | 100000 | 91.4600 | 45.146 ± 2.608 | 37.322..52.969 | 3.267% | 5.273% | 0.000% | 0.000% | 0.000% | 0.1603 |
| semi_isolated_50nm | 100000 | 98.0680 | 49.115 ± 1.537 | 44.504..53.725 | 1.932% | 0.000% | 0.000% | 0.000% | 0.000% | 0.0664 |

## Sobol variance contributions


**contact_60nm** — rank: `mask_cd > dose > resist_threshold > focus`

| source | first-order Sobol | OAT CD sigma (nm) |
|---|---:|---:|
| mask_cd | 0.7543 | 1.798 |
| dose | 0.1371 | 0.700 |
| resist_threshold | 0.0546 | 0.462 |
| focus | 0.0541 | 0.534 |

Sum of first-order indices: 1.0000 (raw 1.0692).

**dense_45nm** — rank: `mask_cd > dose > resist_threshold > focus`

| source | first-order Sobol | OAT CD sigma (nm) |
|---|---:|---:|
| mask_cd | 0.7974 | 2.237 |
| dose | 0.1428 | 1.013 |
| resist_threshold | 0.0598 | 0.666 |
| focus | 0.0000 | 0.030 |

Sum of first-order indices: 1.0000 (raw 1.0061).

**semi_isolated_50nm** — rank: `focus > mask_cd > dose > resist_threshold`

| source | first-order Sobol | OAT CD sigma (nm) |
|---|---:|---:|
| focus | 0.5594 | 1.167 |
| mask_cd | 0.1649 | 0.573 |
| dose | 0.1496 | 0.656 |
| resist_threshold | 0.0679 | 0.433 |

Sum of first-order indices: 0.9418 (raw 0.9418).

## Optimisation before/after

| pattern | setpoint dose / focus | mask bias (nm) | SRAF w/offset (nm) | DOF@5% (nm) | EL@100 (%) | rect area | MEEF | CD 3σ (nm) | yield (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| contact_60nm | 1.0136 / +0.00 nm | +0.378 | 0.00 / 0.0 | 140.0 → 140.0 | 9.71 → 11.54 | 970.9 → 1153.8 | 3.418 → 3.410 | 2.061 → 2.055 | 99.3700 → 99.3600 |
| dense_45nm | 1.0071 / -0.00 nm | -0.138 | 0.00 / 0.0 | 100.0 → 140.0 | 5.94 → 5.94 | 720.0 → 831.7 | 4.245 → 4.232 | 2.608 → 2.605 | 91.4600 → 91.5030 |
| semi_isolated_50nm | 0.9128 / +0.00 nm | +1.181 | 6.13 / 64.3 | 80.0 → 80.0 | 2.11 → 2.30 | 606.1 → 539.3 | 1.125 → 1.061 | 1.537 → 1.426 | 98.0680 → 98.6160 |

## Autograd gradient check

Maximum relative error vs central finite differences: **9.617e-06** (loss torch/numpy difference 7.532e-13).

| parameter | autograd | finite difference | relative error |
|---|---:|---:|---:|
| bias_nm | -16.325618 | -16.325618 | 3.821e-09 |
| dose | 1209.906050 | 1209.903755 | 1.897e-06 |
| focus_nm | 5.190703 | 5.190703 | 3.237e-09 |
| sraf_offset_nm | 4.391470 | 4.391428 | 9.617e-06 |
| sraf_width_nm | -13.368315 | -13.368316 | 6.062e-08 |

## Figures

- [aerial_vs_defocus](../figures/aerial_vs_defocus.png)
- [bossung_dense](../figures/bossung_dense.png)
- [el_dof_curves](../figures/el_dof_curves.png)
- [optimization](../figures/optimizer_convergence.png)
- [process_window_dense](../figures/process_window_dense.png)
- [resist_profile_cd](../figures/resist_profile_cd.png)
- [sobol](../figures/sobol_contributions.png)
- [yield_histogram](../figures/yield_histogram_dense.png)

## Stage runtimes

- calibration: 1.9 s
- fem: 28.4 s
- figures: 0.8 s
- optimize: 48.6 s
- yield: 50.9 s
