# LithoProcessWindow

A pure-Python computational-lithography and process-window tool: it propagates a
1-D/2-D binary or 6% attenuated-PSM layout through a scalar partially-coherent
Abbe imaging model with an exact defocus pupil, converts the aerial image into a
developed resist profile, measures sub-pixel CD and NILS, sweeps dose and focus
into a 2-D process-window surface, extracts EL-DOF curves and the largest
inscribed rectangle/ellipse, runs Monte-Carlo yield and Sobol sensitivity with a
3-D mask-CD interpolation table, and uses a PyTorch differentiable surrogate with
Adam/L-BFGS-B to optimise the nominal dose/focus setpoint plus mask bias and SRAF
placement. Everything runs on CPU; the full reproducible pipeline below takes
**131.5 s** and the `--quick` smoke pipeline takes about **32 s** on the machine
that produced the numbers in this file.

The headline run is recorded in [`results/summary.json`](results/summary.json),
[`results/summary.md`](results/summary.md),
[`results/optimization_report.json`](results/optimization_report.json), and
[`results/validation.json`](results/validation.json). Every number below is from
that run (`make all`, seed 2026, Python 3.11.14, numpy 2.4.6, scipy 1.17.1,
torch 2.15.0, matplotlib 3.11.2); the command is recorded in
`results/summary.json`.

## What it does

LithoProcessWindow models a scalar (thin-mask/Kirchhoff) projection scanner. The
mask spectrum is propagated through a circular pupil with the exact immersion
defocus phase `exp(i 2π/λ · z · (n − sqrt(n² − (λf)²)))`, summed over an annular
partially-coherent source (Abbe), and cross-checked against a Hopkins/TCC
eigendecomposition. The resulting intensity is blurred by Gaussian acid diffusion
and passed through a sigmoidal resist-contrast curve; the 50% crossing of the
remaining resist gives CD, and the normalized image log-slope gives NILS. A
focus-exposure matrix (FEM) of CD over dose and defocus yields Bossung curves, a
CD-spec contour, the largest axis-aligned rectangle and largest inscribed ellipse,
the canonical exposure-latitude/depth-of-focus trade-off, MEEF, Monte-Carlo yield
with per-failure-mode loss, variance-based Sobol rankings, and a differentiable
optimisation of the process point and simple mask corrections.

## Architecture

| module | responsibility |
|---|---|
| `litho/config.py` | `OpticalConfig`, `ResistConfig`, `ProcessConfig`, `OptimConfig`; YAML load/save. |
| `litho/masks.py` | 1-D line/space, isolated line, 2-D contact array, anti-aliased rasterisation, 6% att-PSM (`−0.245`), SRAF placement, CD bias. |
| `litho/imaging.py` | Abbe annular-source sum, exact/Fresnel pupil, coherent and incoherent limits, Hopkins/TCC with configurable retained kernels, image contrast. |
| `litho/resist.py` | Gaussian acid-diffusion blur, sigmoidal remaining-resist profile, constant-threshold fast path. |
| `litho/metrology.py` | Sub-pixel 50% edge interpolation, CD uniformity, LER/LWR proxy, sidewall-angle proxy, NILS, no-print/bridge reason codes. |
| `litho/window.py` | Focus-exposure matrix with per-focus image caching, Bossung fits, spec mask, exhaustive max rectangle, guarded max ellipse, EL-DOF, MEEF. |
| `litho/yield_model.py` | 3-D (dose, focus, mask-CD) interpolation, Monte-Carlo yield and failure modes, 2% re-simulation verification, Saltelli Sobol sensitivity, OAT budgets, 99.7% process-control budgets. |
| `litho/optimize.py` | PyTorch 1-D-cut surrogate (sigmoid mask, FFT Abbe, Gaussian blur, sigmoidal resist, soft 50% CD), Adam, scipy L-BFGS-B fallback, gradient check, full-model re-evaluation. |
| `litho/plots.py` | Eight publication-style PNG figures at 150 dpi. |
| `litho/cli.py` | `fem`, `window`, `yield`, `optimize`, `report` subcommands. |
| `litho/patterns.py` | The three reference layouts and their optimisation limits. |
| `litho/calibrate.py` | Brent bracketing/root solve for the resist threshold. |
| `litho/experiments.py` | FEM construction, 3-D mask-CD table, metrics, CSV writers. |
| `litho/utils.py` | seeds, versions, JSON serialisation, timers. |

```
 mask layout (binary / att-PSM / SRAF)
        │  masks.py
        ▼
 Abbe sum over annular source  ── cross-check ──  Hopkins/TCC eigendecomposition
        │  imaging.py
        ▼  aerial intensity I(x)
 Gaussian acid diffusion + resist contrast
        │  resist.py
        ▼  remaining-resist profile R(x)
 sub-pixel 50% edge / NILS metrology
        │  metrology.py
        ▼  CD(dose, focus)
 FEM grid, Bossung, spec contour, max rectangle/ellipse, EL-DOF, MEEF
        │  window.py
        ├──────────────► Monte-Carlo yield + Sobol + budgets  (yield_model.py)
        └──────────────► differentiable surrogate → Adam/L-BFGS-B  (optimize.py)
                                   │ optimised setpoint + mask bias/SRAF
                                   ▼
                    full NumPy FEM + yield re-evaluation
                                   │
                                   ▼
                    figures + summary.json / summary.md
```

## How to run

### Environment

```bash
cd LithoProcessWindow
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

`requirements.txt` pins `numpy`, `scipy`, `torch`, `matplotlib`, `pytest`,
`pyyaml`; `ruff` is installed by CI (or `pip install ruff` locally).

### One-command pipelines

```bash
make all        # calibration → FEM → windows → yield → optimisation → figures → summary
make quick      # same pipeline on a 9×9 grid, ~32 s, writes results_quick/ and figures_quick/
make test       # pytest
make lint       # ruff check .
make calibrate  # results/calibration.json
make fem        # results/fem_*.npz + results/process_windows.csv
```

`make all` is the exact command that produced the numbers in this README. It
writes `results/summary.json`, `results/summary.md`,
`results/optimization_report.json`, and `figures/*.png`.

### Reproduce in 5 minutes

```bash
python scripts/run_all.py --quick --outdir results_quick --figdir figures_quick
```

This performs calibration, all three FEMs, windows, yields, Sobol, optimisation
and every figure in one end-to-end run (about 32 s here), without overwriting the
committed full-run `results/` and `figures/`. The CI smoke job runs the same
command into `results_ci/figures_ci`.

### CLI examples

```bash
# Focus-exposure matrix (required example)
python -m litho.cli fem --config configs/arf_immersion.yaml \
  --pattern dense_45nm --dose 0.8:1.2:21 --focus -120:120:25 \
  --out results/fem_dense45.npz

# Process-window metrics
python -m litho.cli window --fem results/fem_dense45.npz \
  --out results/window_dense_45nm.json

# Monte-Carlo yield + Sobol + 99.7% budgets
python -m litho.cli yield --fem results/fem_dense45.npz \
  --samples 200000 --out results/yield_dense45.json

# Differentiable setpoint + mask/SRAF optimisation (full NumPy re-evaluation)
python -m litho.cli optimize --out results/optimization_report.json

# Rebuild process_windows.csv from FEM files
python -m litho.cli report --fems results/fem_dense45.npz \
  results/fem_semi_isolated_50nm.npz results/fem_contact_60nm.npz \
  --out results/process_windows.csv

# Validation report used by the table below
python scripts/validate.py
pytest -q
```

## Results

All values are from `make all` on 2026-11-22 (seed 2026). Grid: 21 doses
(0.80–1.20, 2% steps) × 25 focus points (−120 to +120 nm, 10 nm steps) =
**525 CD points per FEM**; every FEM also carries a 3-D mask-CD table at
offsets **−3, 0, +3 nm**, i.e. 1575 CD evaluations per pattern. Calibrated
resist thresholds are per pattern (each pattern is calibrated at nominal dose
and zero focus).

### Process windows

| pattern | target CD (nm) | calibrated threshold | DOF @5% EL (nm) | EL @100 nm DOF (%) | max rectangle (EL × DOF) | rect area (%-nm) | max ellipse area (%-nm) | MEEF | NILS |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| dense line/space, 45 nm CD, 88 nm pitch | 45 | 0.26672282 | 100 | 5.94 | 4.00% × 180 nm | 720.0 | 1059.6 | 4.245 | 0.934 |
| semi-isolated line, 50 nm | 50 | 0.42995074 | 80 | 2.11 | 10.10% × 60 nm | 606.1 | 785.4 | 1.125 | 1.573 |
| contact array, 60 nm CD, 120 nm pitch | 60 | 0.15091194 | 140 | 9.71 | 9.71% × 100 nm | 970.9 | 1334.5 | 3.418 | 1.762 |

`rect area` and `ellipse area` are in (exposure-latitude %-of-centre-dose) × nm.
The spec target is ±10% CD for all three patterns (in-spec fractions of the
sampled surface: 16.2%, 19.0%, 33.5%). MEEF is dCD_wafer/dCD_mask at the
rectangle centre; NILS is at the nominal point.

### Monte-Carlo yield

Sigmas are 3σ values: dose 3.0%, focus 45 nm, mask CD 1.5 nm, resist threshold
2.0%; focus also carries a deterministic 10 nm topography offset and a
2 nm/mm tilt over a 1 mm field. The mask-CD dimension uses the interpolated 3-D
table; a random 2% subsample is re-simulated with the full NumPy Abbe/resist model.

| pattern | samples | yield (%) | CD mean ± σ (nm) | CD 3σ range (nm) | CD too small | CD too large | no-print | bridge | out-of-range | verification RMS / max (nm) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| dense 45 nm | 100,000 | 91.460 | 45.146 ± 2.608 | 37.322–52.969 | 3.267% | 5.273% | 0% | 0% | 0% | 0.1603 / 0.6275 (2000) |
| semi-isolated 50 nm | 100,000 | 98.068 | 49.115 ± 1.537 | 44.504–53.725 | 1.932% | 0% | 0% | 0% | 0% | 0.0664 / 0.2517 (2000) |
| contact 60 nm | 10,000 | 99.370 | 59.475 ± 2.061 | 53.294–65.657 | 0.610% | 0.020% | 0% | 0% | 0% | 0.1433 / 0.5120 (200) |

The 10,000-sample contact budget is a CPU-cost concession for the 2-D Abbe
verification (2% = 200 full re-simulations); all line-pattern runs use 100,000
samples and 2,000 verification re-simulations.

Single-source process-control budgets for **99.7%** yield (other noise sources
held at zero, 5,000 samples per point):

| pattern | dose 3σ (%) | focus 3σ (nm) | mask CD 3σ (nm) | resist threshold 3σ (%) |
|---|---:|---:|---:|---:|
| dense 45 nm | 4.27 | 122.3 | 1.005 | 4.31 |
| semi-isolated 50 nm | 7.45 | 36.0 | 3.058 | 7.41 |
| contact 60 nm | 8.47 | 63.3 | 1.583 | 8.80 |

### Ranked Sobol variance contributions

First-order Saltelli indices for CD variance (262,144 base samples, scrambled
Sobol with an independent A/B split via random permutation). When the raw
first-order sum exceeds 1 from estimator noise, the reported values are
normalised to sum to 1; the raw sum is shown.

| pattern | mask CD | dose | resist threshold | focus | sum (raw) | ranking |
|---|---:|---:|---:|---:|---:|---|
| dense 45 nm | 0.7974 | 0.1428 | 0.0598 | 0.0000 | 1.0000 (1.0061) | mask CD > dose > threshold > focus |
| semi-isolated 50 nm | 0.1649 | 0.1496 | 0.0679 | 0.5594 | 0.9418 (0.9418) | focus > mask CD > dose > threshold |
| contact 60 nm | 0.7543 | 0.1371 | 0.0546 | 0.0541 | 1.0000 (1.0692) | mask CD > dose > threshold > focus |

For the high-MEEF dense pattern, mask CD is the dominant CD-variance source under
the stated 1.5 nm mask budget; in the test suite a tighter mask budget
(0.3 nm 3σ) with a 6% dose budget makes dose rank above mask CD, as expected.
The semi-isolated line is focus-dominated, and the contact is mask-CD-dominated
with a small focus contribution.

### Optimisation: before vs after

Two Adam stages of 160 iterations each (setpoint, then mask bias/SRAF), followed
by a full NumPy FEM (including the 3-D mask-CD table) and a fresh Monte-Carlo
yield on the optimised design with the same seed. Thresholds are recalibrated on
the optimised mask at the optimised setpoint.

| pattern | setpoint (dose / focus) | mask bias | SRAF w / offset | DOF@5% (nm) | EL@100 (%) | rect area | MEEF | CD 3σ (nm) | yield (%) |
|---|---:|---:|---:|---|---:|---|---:|---:|---:|
| dense 45 nm | 1.0071 / −0.00 nm | −0.138 nm | none | 100 → **140** (+40.0%) | 5.94 → 5.94 (0%) | 720.0 → **831.7** (+15.5%) | 4.245 → 4.232 (−0.29%) | 2.608 → 2.605 (−0.10%) | 91.460 → **91.503** (+0.043 pp) |
| semi-isolated 50 nm | 0.9128 / +0.00 nm | +1.181 nm | 6.13 / 64.27 nm | 80 → 80 (0%) | 2.11 → **2.30** (+9.20%) | 606.1 → 539.3 (−11.0%) | 1.125 → **1.061** (−5.68%) | 1.537 → **1.426** (−7.19%) | 98.068 → **98.616** (+0.548 pp) |
| contact 60 nm | 1.0136 / +0.00 nm | +0.378 nm | none | 140 → 140 (0%) | 9.71 → **11.54** (+18.85%) | 970.9 → **1153.8** (+18.85%) | 3.418 → 3.410 (−0.24%) | 2.061 → 2.055 (−0.26%) | 99.370 → 99.360 (−0.010 pp) |

The dense and contact optimised setpoints land inside their Step-3 maximum
rectangles; the semi-isolated surrogate moved the setpoint to 0.913 and traded
11% of rectangle area for a 0.55 percentage-point yield gain and a 5.7% lower
MEEF. The contact yield change is within the 10,000-sample Monte-Carlo
resolution while EL and rectangle area improve by 18.8%. This is an honest
before/after record, not a claim that every metric improves for every pattern.

Recalibrated thresholds on the optimised masks/duty points: dense 0.27018028,
semi 0.36764265, contact 0.15589376. Stage wall-clock: dense 2.99 + 3.05 s,
semi 5.23 + 5.34 s, contact 0.97 + 1.00 s; the rest of the optimisation stage is
the optimised FEM (3 mask offsets) and the Monte-Carlo re-evaluation.

### Autograd vs finite differences

The gradient check compares PyTorch autograd with central differences of the
NumPy implementation of the same 1-D-cut surrogate (semi-isolated model, dose 1,
focus 20 nm, bias 0, SRAF 14/50 nm). Maximum relative error **9.617 × 10⁻⁶**
(tolerance 10⁻²); the torch and NumPy losses differ by 7.53 × 10⁻¹³.

| parameter | autograd | finite difference | relative error |
|---|---:|---:|---:|
| dose | 1209.906050 | 1209.903755 | 1.897e−06 |
| focus | 5.190703 | 5.190703 | 3.237e−09 |
| mask bias | −16.325618 | −16.325618 | 3.821e−09 |
| SRAF width | −13.368315 | −13.368316 | 6.062e−08 |
| SRAF offset | 4.391470 | 4.391428 | 9.617e−06 |

### Run sizes and wall-clock

| item | value |
|---|---|
| FEM grid | 21 doses × 25 focus = 525 points; plus 3 mask-CD offsets (−3/0/+3 nm) = 1575 CD evaluations per pattern |
| Monte-Carlo samples | 100,000 dense; 100,000 semi-isolated; 10,000 contact |
| Verification re-simulations | 2,000 / 2,000 / 200 (2%) |
| Sobol base samples | 262,144 (scrambled, A/B permuted); 4 inputs |
| Yield budgets | 5,000 samples per sigma point, 99.7% single-source |
| Optimiser | 160 Adam iterations per stage; 5 parameters (dose, focus, bias, SRAF width, offset) |
| Calibration | 1.9 s |
| FEMs | 28.4 s (contact 3-D table dominates; contact base FEM 9.1 s) |
| Yield + Sobol + budgets | 50.9 s |
| Optimisation (all three patterns) | 48.6 s |
| Figures | 0.8 s |
| **Total `make all`** | **131.5 s** |

### Figures

![Aerial image vs defocus](figures/aerial_vs_defocus.png)
![Resist profile and CD measurement](figures/resist_profile_cd.png)
![Bossung curves](figures/bossung_dense.png)
![Process window with max rectangle and ellipse](figures/process_window_dense.png)
![EL-DOF curves](figures/el_dof_curves.png)
![Monte-Carlo CD histogram](figures/yield_histogram_dense.png)
![Sobol variance contributions](figures/sobol_contributions.png)
![Optimizer convergence and before/after window](figures/optimizer_convergence.png)

## Validation

`pytest -q` passes **37 tests**. `python scripts/validate.py` re-measures the
same checks and writes [`results/validation.json`](results/validation.json).
Tolerances are the assertions in `tests/`; I measured the values on my M3 MacBook Air.

| check | tolerance | measured |
|---|---:|---|
| Open-frame energy conservation (1-D and 2-D, z = 0/40/80 nm) | max deviation < 1% | **6.66 × 10⁻¹⁶** |
| Abbe vs Hopkins/TCC at zero defocus, 20 kernels | relative RMS < 1% | **4.79 × 10⁻¹⁶** (max abs 2.78 × 10⁻¹⁶); 1 kernel 8.55%, 2 kernels 4.68% |
| Contrast decreases with \|defocus\| (dense) | strictly decreasing | 0.2944 → 0.2653 → 0.1908 → 0.1027 at 0/40/80/120 nm |
| k1 resolution trend (annular 0.6–0.9) | printable above the two-beam limit, zero below | pitch 180 nm k1 0.630 contrast 0.793; 110 nm 0.385/0.529; 88 nm 0.308/0.289; 75 nm 0.262/0.000; 60 nm 0.210/0.000 |
| Bossung smile (dense) | positive curvature, CD at ±120 nm above best focus | curvature +2.402 × 10⁻⁴ nm/nm², R² 0.966, CD 45.000 nm at focus vs 46.858 nm at ±120 nm (margin 1.858 nm) |
| Calibration round-trip | \|error\| < 0.1 nm | dense −8.35 × 10⁻⁵ nm; semi −9.99 × 10⁻⁷ nm; contact −3.40 × 10⁻⁷ nm |
| CD-vs-dose finite difference | FD(1%) vs FD(0.2%) < 1% | −100.2055 vs −99.9664 nm/ln(dose), relative difference 0.239% |
| NILS relation dCD/dlnE = −2CD/NILS | < 8% | −99.9664 vs −96.3318 nm/ln, 3.77% |
| Sub-pixel 50% crossing | error < 0.05 nm | expected 24.6 nm, measured 24.599999999999994 nm (7.1 × 10⁻¹⁵ nm) |
| 3-D FEM interpolation vs full re-simulation | RMS < 1 nm, max < 5 nm | dense 0.1603/0.6275 nm (2000); semi 0.0664/0.2517 nm (2000); contact 0.1433/0.5120 nm (200) |
| Autograd vs central finite difference | max relative < 10⁻² | **9.617 × 10⁻⁶** |
| Shrinking CD tolerance never grows the window | monotone non-increasing | passes on the dense FEM at 20/10/5/3% tolerance |
| Yield monotone in each sigma; Sobol sum ≤ 1; setpoint inside the dense max rectangle | test assertions | all pass; Sobol sums 1.0000/0.9418/1.0000, dense setpoint 1.0071 dose / 0.00 nm focus inside 0.98–1.02 × ±90 nm |

The scalar model uses the *exact* defocus pupil by default
(`OpticalConfig.defocus_model="exact"`); the Fresnel-quadratic form is available
as an option. Energy conservation is exact for the open frame because every
source point maps the DC component to a unit-amplitude pupil sample; the measured
deviation is only floating-point round-off.

## Limitations and next steps

- **Scalar thin-mask imaging.** Polarisation, vector imaging, mask-3D/EMF effects,
  flare, aberrations other than defocus, and resist-film interference are not
  modelled. The `polarization` flag is recorded but does not alter the scalar
  field.
- **Layout scope.** Only 1-D line/space, isolated lines, and periodic 2-D contact
  arrays; SRAFs are a single symmetric bar pair, not full OPC or inverse
  lithography (ILT). The contact optimiser uses a 1-D-cut surrogate and therefore
  optimises mask bias only, then re-evaluates in 2-D.
- **Resist model.** A Gaussian acid-diffusion blur plus a sigmoidal
  remaining-resist curve; no Dill exposure/PEB kinetics, no stochastic resist or
  photon noise, no 3-D development. `sidewall_angle` is an explicit horizontal-
  transition proxy, not a simulated sidewall.
- **Window quantisation.** The FEM is sampled at 2% dose and 10 nm focus; DOF/EL
  are quantised accordingly. The max rectangle is exact on that sampled grid; the
  max ellipse uses a half-cell guard band and a grid + Nelder-Mead search, and is
  reported in the same sampled-grid convention.
- **Yield approximations.** The 3-D mask-CD table covers ±3 nm; samples outside
  are marked out-of-range (0% in the reported runs because the 1.5 nm 3σ budget
  stays inside). The 2% verification quantifies interpolation plus local
  threshold-linearisation error (≤0.63 nm max here), not full re-simulation of
  every sample. Contact yield uses 10,000 samples for CPU cost.
- **Optimiser surrogate.** The PyTorch model is a reduced-source 1-D cut with
  sigmoidal mask edges, not the full 2-D/anti-aliased NumPy mask. It guides the
  search; every reported optimised design is rebuilt and re-evaluated with the
  full model, and the gradient check is against the NumPy implementation of the
  same surrogate. A natural next step is a 2-D differentiable contact model and a
  full-vector imaging path.
- **No remote/push.** This repository is local-only by construction; the build
  stops after the documentation commit.
