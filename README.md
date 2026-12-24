# Privacy-Budget Admissibility of Differentially Private Mechanisms: Closed-Form Boundaries and Selection

Reproducibility package accompanying the manuscript of the same title. It contains the
simulation code, the datasets, the derived data tables, the figures of the manuscript,
and the supplementary material. No analysis in the paper relies on material that is not
included here or publicly available (see *Data* below).

## Repository layout

| Path | Description |
| --- | --- |
| `code/` | Simulation and analysis code (see below) |
| `data/` | Datasets used by the real-data scenarios (see *Data*) |
| `results.zip` | Archive of the `results/` directory (the GitHub web uploader accepts at most 100 files per upload); it contains `results/tables/` (delivered data tables of the manuscript, markdown), `results/seed30_tables/` (30-seed extension tables, markdown), `results/supplementary_tables/` (supplementary experiment tables and their json records), `results/derived/` (per-estimator-variant aggregation used by the supplementary comparisons) and `results/figures/` (the five figures of the manuscript, PDF) |
| `supplementary/` | Supplementary material: LaTeX source and compiled PDF (Tables S1--S4) |

Extract `results.zip` at the repository root before running the scripts that read the
results tables, so that the paths `results/tables`, `results/derived`, etc. exist:

```bash
unzip results.zip
```

### Code

| File | Description |
| --- | --- |
| `simulation.py` | Main simulation kernel: five mechanisms, calibration, privacy accounting, the 15 policies, the 13 scenarios |
| `experiments.py` | Accounting and statistics driver: Skellam ledger, boundary tightness, global budget, Holm correction, deployment diagnostic |
| `post_analysis.py` | Derived tables from the main simulation output |
| `end_to_end_utility.py` | End-to-end utility check |
| `deployment_criterion.py` | Calibration diagnostic |
| `deployment_flowchart.py`, `deployment_overhead.py` | Deployment flowchart and runtime overhead measurement |
| `verify_skellam.py`, `check_gauss_approx.py` | Independent accounting verification |
| `plot_style.py`, `plot_figures.py` | Journal plotting style and the script that renders the five manuscript figures from the data tables |
| `verify_boundary_optimality.py` | Numerical verification of the boundary-support proposition |
| `iris_supplementary.py` | Supplementary Iris experiment |
| `seed_extension.py` | 30-seed extension tables |
| `context_estimator_ablation.py`, `estimator_comparison.py` | Context-estimator variants and their comparison |
| `calibration_severity.py`, `coverage_grid.py` | Mis-calibration severity and experiment coverage grid |
| `lookup_vs_learners.py`, `eps_alpha_delta.py` | Direct lookup-vs-learner paired tests and epsilon/alpha/delta scans |

## Requirements

Python 3.12 with the packages listed in `requirements.txt`
(tested with numpy 2.4.4, scipy 1.16.2, pandas 2.3.2, matplotlib 3.10.3).

## Reproducing

Run from the `code/` directory; all data and output paths are resolved relative to the
repository top level:

```bash
cd code
python simulation.py            # main simulation (13 scenarios x 15 policies x 15 seeds)
python experiments.py           # accounting, statistics, global-budget tables
python post_analysis.py         # derived tables
python end_to_end_utility.py    # end-to-end utility
python deployment_criterion.py  # deployment diagnostic
python plot_figures.py          # figures (PDF) from the data tables
```

Set `PYTHONIOENCODING=utf-8` (or run with `python -X utf8`) on Windows consoles.

Supplementary analyses are produced by the remaining scripts in `code/`, e.g.
`python seed_extension.py`, `python context_estimator_ablation.py v1`,
`python calibration_severity.py`, `python coverage_grid.py`,
`python estimator_comparison.py`, `python lookup_vs_learners.py`,
`python eps_alpha_delta.py`. `estimator_comparison.py` and `lookup_vs_learners.py`
read the per-variant aggregation in `results/derived/` written by
`context_estimator_ablation.py`.

## Data

* **Adult** - public dataset from the UCI Machine Learning Repository
  (<https://archive.ics.uci.edu/dataset/2/adult>), provided here as `adult.csv`.
* **Iris** - public dataset from the UCI Machine Learning Repository
  (<https://archive.ics.uci.edu/dataset/53/iris>), provided here as `iris.csv`
  and used only in the supplementary material.
* **iot_sensor.csv** and **healthcare.csv** - synthetic series generated for the
  two real-data scenarios; they contain no personal data.

## Conventions

* Cumulative rewards are reported as mean +/- population standard deviation over 15 seeds.
* Statistical tests: paired two-sided t-tests with Holm-Bonferroni correction and
  Cohen's d_z; TOST equivalence with a +/-1% margin; percentile bootstrap for average ranks.

## License

MIT (see `LICENSE`).
