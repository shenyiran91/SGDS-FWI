# Benchmark Experiment Scripts

This directory contains a compact subset of benchmark-model scripts for
Marmousi, Overthrust, and Sigsbee2A. The package intentionally does not include
all exploratory sweeps, debug scripts, or every patchification variant from the
experiment machine. The goal is to provide the core SGDS workflows needed to
understand and reproduce the manuscript experiments.

## Marmousi

- `marmousi/fwi.py`: baseline FWI utilities.
- `marmousi/run_sgds_marmousi.py`: main SGDS workflow.
- `marmousi/run_sgds_marmousi_noinit_ap3.py`: SDEdit-initialization ablation.
- `marmousi/plot_marmousi_summary.py`: summary plotting.

## Overthrust

- `overthrust/fwi.py`: baseline FWI utilities.
- `overthrust/run_sgds_overthrust.py`: main SGDS workflow.
- `overthrust/run_sgds_overthrust_noinit_ap3.py`: no-SDEdit initialization ablation.
- `overthrust/run_sgds_overthrust_l2seed_ap3.py`: L2-seed SGDS comparison.
- `overthrust/plot_final_summary.py`: summary plotting.

## Sigsbee2A

- `sigbee2A/fwi_baselines.py`: baseline FWI scripts.
- `sigbee2A/run_master_sgds_fwi.py`: main SGDS driver.
- `sigbee2A/run_sgds_v3.py`: SGDS implementation used by the driver.
- `sigbee2A/calc_metrics.py`: metric calculation.
- `sigbee2A/plot_sigsbee2a_summary.py`: summary plotting.
- `sigbee2A/sigsbee2a_metrics_unified.json`: compact metrics summary.

Full numerical reproduction requires the external benchmark models and the
pretrained diffusion checkpoint described in the root README.

