# DARCO — research artifact

**Certifiable online appointment scheduling via residual capacity optimization and structural equivalence**

DARCO evaluates candidate bookings using structural equivalence, reusable dynamic programming, Lagrangian bounds, and selective MILP refinement. This artifact contains the code and synthetic data for the computational study.

## Contents

| Directory or file | Purpose |
|---|---|
| `darco_final/` | Separate exact validation and scaling experiments; reference MILP models and DARCO implementation |
| `darco_phase5/` | Developmental validation, benchmarking and exploratory sequential experiments |
| `data/` | Archived numerical inputs for manuscript figures (copies of experiment results) |
| `replication_check/` | Archived repeat of the separate exact validation |
| `figures.py` | Regenerates the nine manuscript figures from archived results |
| `requirements.txt` | Python dependencies |

## Setup and reproduction

Python 3 is required. The archived solver environment used NumPy 2.3.5 and SciPy 1.17.0 on Linux x86-64. The requirements file specifies compatible minimum versions for the analysis and plotting tools.

```sh
python -m pip install -r requirements.txt
python figures.py
```

To rerun the separate validation, run the following from the artifact root:

```sh
cd darco_final
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python confirm.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scale_check.py
```

For the developmental experiments, follow `darco_phase5/README.md`. Reruns overwrite CSV files in the respective experiment directories; use a fresh copy if preserving archival measurements. The root `data/` directory contains the archived results used for figures and is not overwritten by these experiment commands.

## Interpretation

The separate validation includes 120 synthetic instances, 109 with feasible current actions. In the grouped DARCO mode, 1,068 candidates form 415 structural-equivalence classes, with 107 optimal and 99 certified decisions. The archived median paired speedup over grouped joint MILP is 1.35. A repeat of the validation reproduced the non-timing fields of all 327 method-instance records; wall-clock times differ.

All experimental data are synthetic. No customer records, production deployment or Laravel integration are included. Certificates apply to the finite-scenario perfect-information residual packing model, not to the optimal stochastic online policy. The sequential simulation is exploratory and does not establish an acceptance advantage over the weighted-gap baseline. The larger scaling experiments have no independent exact reference optimum.

ChatGPT (OpenAI) assisted with research formulation, mathematical derivation, code and computational experiments, analysis, manuscript preparation and figures. The human authors reviewed the methodology, mathematical formulations and experimental results.
