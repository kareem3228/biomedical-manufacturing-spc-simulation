# Biomedical Manufacturing SPC Simulation

This repository contains the course project paper and a reproducible simulation comparing three statistical process control (SPC) charts for detecting shifts in a biomedical manufacturing measurement.

## What the study does

The experiments compare Shewhart, two-sided tabular CUSUM, and EWMA charts using simulated independent observations. The primary experiment uses a standard normal process with persistent mean shifts of 0.25, 0.5, 1, 2, and 3 standard deviations. It estimates average run length (ARL) and Monte Carlo confidence intervals.

The study uses simulated measurements; it does not use factory data or establish that a chart is validated for a real production line.

## Reproduce the experiments

The Conda environment pins Python and the package versions used for the project. Create it once:

```bash
conda env create -f environment.yml
```

Then run the simulation from this directory:

```bash
conda run -n spc-biomedical python run_experiments.py
```

Alternatively, install the pinned packages with pip and run the script:

```bash
python -m pip install -r requirements.txt
python run_experiments.py
```

The script uses fixed random seeds. The main experiment uses 100,000 replications per chart and condition. Sensitivity and Student-t(5) assumption checks use 50,000 replications per setting.

## Assumptions and limits

- The modeled observations are independent. The primary model is normal, with known target mean and standard deviation.
- Chart limits are fixed constants in the script. They were calibrated to a target in-control ARL of about 370 before these runs; the script does not perform that calibration.
- The Student-t(5) check uses unit-variance observations and keeps the normal-calibrated limits fixed. Its in-control false-alarm rate therefore changes; its shifted ARLs are not an equal-false-alarm comparison.
- Results describe the stated simulation only. They do not replace validation with production measurements or establish device quality or regulatory compliance.

## Files and outputs

Running `run_experiments.py` creates or updates:

| File | Contents |
| --- | --- |
| `main_results.csv` | Primary ARL estimates and confidence intervals |
| `detection_reductions.csv` | Detection delay reductions relative to Shewhart |
| `benchmark_comparison.csv` | CUSUM comparison with published benchmark values |
| `sensitivity_results_reproduced.csv` | Reproduced EWMA and CUSUM parameter sensitivity results |
| `assumption_sensitivity_results.csv` | Normal versus standardized Student-t(5) robustness results |
| `arl_comparison.png` | ARL versus mean-shift figure |
| `sensitivity.png` | Chart parameter sensitivity figure |

The paper source and compiled PDF are `SPC_Biomedical_IEEE_Paper.tex` and `SPC_Biomedical_IEEE_Paper_Final.pdf`. The PowerPoint presentation is included for the course presentation. `sensitivity_results.csv` is a supplied reference output; the script does not read or overwrite it. The script writes its reproduced sensitivity table to `sensitivity_results_reproduced.csv`.

## Software versions

See `environment.yml` for the Conda environment and `requirements.txt` for the pinned Python packages.
