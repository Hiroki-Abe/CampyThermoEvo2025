# CampyThermoEvo

Data and code for

Abe HF, Kawasaki S, Yoshinari T, Ohnishi T. Simulating the selection of
heat-resistant *Campylobacter jejuni* during repeated heating, from the
variability measured among and within strains. *Microbiology Spectrum* (2026).

## Contents

```
data/            plate counts at 55 °C (Cam_all_55C_2024_01_31.csv), synthetic test data
campyevo/        Python package (data handling, Stan fitting, simulation, figures)
stan/            multilevel Weibull model (Eqs. 1-4)
notebooks/       01-04, run in order
figures_manual/  Fig. 2 and Fig. S7
results/tables/  output tables from our run
tests/           tests of the simulation engine
```

## Data

`data/Cam_all_55C_2024_01_31.csv` contains the plate counts of Abe & Kawasaki
(2024, 2025). Experimental procedures are described there.

| column | description |
|---|---|
| `Strain_Name` | strain |
| `rep_ID` | replicate experiment |
| `t_heat` | heating time (min) |
| `n_dilu` | number of 10-fold dilutions |
| `V` | plated volume (mL) |
| `Nt_count` | colony count |

Excluded in the analysis (see `campyevo/data.py`): RIMD 0366027, RIMD 0366043
and IFTK 344; for IFTK 33, the first three replicates (`rep_ID` 1-3), which
were measured on a coarser time grid. The remaining data are 50 strains, 150
survival curves and 1,276 plate counts.

## Notebooks

| Notebook | Output |
|---|---|
| `01_fit_multilevel_model` | model fit, Fig. 1, Tables S1a-b |
| `02_main_simulations` | Figs. 3-6, Figs. S2, S8 |
| `03_supplementary_analyses` | Text S2, Figs. S1, S3-S6, Tables S2-S5 |
| `04_figures_powerpoint` | figure files (PPTX/PDF) and legends |

The tables in `results/tables/` can be used to check the values in the paper
without running the notebooks.

## Setup

```bash
conda env create -f environment.yml
conda activate campyevo
python -m pytest tests -q
```

Without conda: `pip install -r requirements.txt`, then install CmdStan with
`python -c "import cmdstanpy; cmdstanpy.install_cmdstan()"`.

Run the notebooks in `notebooks/` in the order 01 to 04. Simulation results are
cached in `results/sims/`. `CAMPYEVO_QUICK=1` runs a reduced version for
testing.

## Notation

| Paper | Code |
|---|---|
| ln δ<sub>mean</sub>, ln p<sub>mean</sub> | `Posterior.mu_inter` |
| COV<sub>inter</sub>, COV<sub>intra</sub> | `Posterior.cov_inter`, `Posterior.cov_intra` |
| *N*<sub>cell</sub> | `SimSettings.n_cell` |
| *n* | `SimSettings.n_carry` |
| *L* | `SimSettings.L` |
| *t*<sub>heating</sub> | `SimSettings.t_heating` |

The Stan model and the Python code both use `inter` and `intra`. The names
`between` and `within` appear only in the stored output of the earlier PyStan
2.19 fit, which `Posterior.from_pystan_pickle` can read: there the same three
quantities are `Paras0_between`, `cov_between` and `cov_within`.

## License

Code: MIT. Data: CC BY 4.0. See `LICENSE` and `CITATION.cff`.

The code used in the previous version is in the
[`v0-original`](https://github.com/Hiroki-Abe/CampyThermoEvo2025/tree/v0-original)
branch.
