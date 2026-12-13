# DARCO — final supplementary research checks

This directory contains the separate validation and scaling experiments. All inputs are synthetic. There is no production system, historical user dataset, or Laravel integration.

## Reproduce
Python 3 with NumPy, SciPy (MILP/HiGHS), and pandas (optional analysis). Tested with NumPy 2.3.5, SciPy 1.17.0 on Linux x86_64.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python confirm.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scale_check.py
```

`confirm.py`: fixed new seed 78162026; 120 small instances, 109 with feasible current actions; four service classes; one to four workers; two equiprobable scenarios. Enumerated per-action/scenario MILPs, grouped enumeration, joint MILP and grouped joint MILP agree in optimum. Validates all expanded lower/upper bounds and selected regret certificates for three compression modes with budget 4 scenario refinements. The budget counts refinement calls, not elapsed time. Timing excludes common action generation; grouped joint MILP timing also excludes precomputed grouping. All timing results are exploratory wall-clock measurements; not a universal speedup guarantee.

`scale_check.py`: new seed 6172026; 24 systems with 10, 40 or 100 workers, 48–144 time units and nine classes; repeated profiles and calendars vs heterogeneous skills and blocked intervals. Two timings per method, one forecast scenario, no exact refinement. Timings exclude common action generation. No independent exact solution for these larger instances; certificates are conditional on the finite-scenario model and validated implementation, not long-run acceptance. Auto compression uses a heuristic threshold of 16 candidates and at least 25% repetition in (old signature ID, offset, duration). It can miss other symmetries and does not guarantee runtime improvement.

`window.py` is the phase-5 implementation extended with the optional integrated auto-compression gate; `legacy.py`, `run.py` are inherited dependencies. `confirm.csv` and `scale_check.csv` are the recorded results. All objective scores in the validation use equal scenario weights. The finite scenario perfect-information packing objective is a proxy for online future utility, not the true optimal online policy. There is no evidence of statistically significant long-run acceptance superiority over the weighted-gap baseline in the preceding phase-5 simulation.

The developmental and separate validation results are distinct experimental blocks, not a single preregistered experiment.
