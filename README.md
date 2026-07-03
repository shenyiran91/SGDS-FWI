# SGDS-FWI

Reproducibility source code for the manuscript:

**Diffusion-guided optimization for full waveform inversion**

This repository contains the implementation used for the SGDS-FWI experiments,
including GeoFWI automation, benchmark-model scripts, diffusion-prior inference,
ablation utilities, and metric-recomputation scripts. The package is organized
for review, reuse, and public reproducibility.

## Version

- Code version: `v1.0`
- Manuscript target: preprint / revised Geophysics submission, July 2026
- Primary method: SGDS, a split diffusion-guided optimization scheme for FWI
- Main pretrained checkpoint expected by the scripts: `model-300.pt`

The code was packaged from the authors' experiment directories after the
revision experiments. Private machine paths and large binary outputs are not
included; update the placeholder paths in the configuration and scripts before
running the code on a new machine.

## What Is Included

```text
SGDS_FWI_supplemental_code/
├── src/
│   ├── auto_eval.py
│   ├── loss.py
│   └── denoising_diffusion_pytorch/
├── experiments/
│   ├── geofwi/
│   │   ├── run_case.py
│   │   ├── run_case_cost_profile.py
│   │   ├── run_sgds_init_ablation.py
│   │   └── geofwi_oriented_stats.py
│   └── benchmarks/
│       ├── marmousi/
│       ├── overthrust/
│       └── sigbee2A/
├── reproducibility/
│   ├── repro_audit/
│   └── automation_summaries/
├── configs/config.yaml
├── docs/figures/example_geofwi_salt_case.jpg
├── demo_outputs/figures/
├── notebooks/geofwi_result_preview.ipynb
├── MODEL_CHECKPOINTS.md
├── THIRD_PARTY_NOTICES.md
├── requirements.txt
└── LICENSE
```

## What Is Not Included

This repository does not include:

- pretrained diffusion model weights (`.pt`, `.pth`, `.ckpt`);
- large GeoFWI/OpenFWI arrays (`.npy`, `.npz`, `.pt`);
- generated observed-data binaries;
- manuscript tensor outputs or intermediate result files;
- compiled binary executables.

The DDPM checkpoint is required for full SGDS/SDEdit/Tweedie/MPGD reproduction.
See `MODEL_CHECKPOINTS.md` for expected checkpoint filenames and SHA256 checksums.

## Recommended Environment

The full experiments are GPU-oriented. A tested-style environment is:

- Linux workstation or cluster node
- Python `3.10` or newer
- PyTorch `>=2.0` with CUDA support
- Deepwave installed for differentiable acoustic wave propagation
- CUDA-capable NVIDIA GPU for full FWI/SGDS experiments

Install Python dependencies with:

```bash
pip install -r requirements.txt
```

The minimal package requirements are:

```text
torch>=2.0
torchaudio
deepwave
scipy
numpy
matplotlib
hydra-core
omegaconf
einops
ema-pytorch>=0.4.2
accelerate
tqdm
pillow
```

Some audit scripts also use `scikit-image` for PSNR/SSIM calculation. Install it
if you run those scripts:

```bash
pip install scikit-image
```

## Data and Checkpoint Setup

The default configuration in `configs/config.yaml` uses placeholder paths:

```yaml
result_folder_path: /path/to/SGDS_FWI/result
dataset_path: /path/to/GeoFWI_data/geofwi.npy
training_data_path: /path/to/GeoFWI_data/normalized_fwi.pt
```

For a new machine, either reproduce this directory structure or edit
`configs/config.yaml` and the path constants inside the experiment scripts.

Required external files for full GeoFWI reproduction:

- `geofwi.npy`: GeoFWI/OpenFWI velocity models used for testing/training
- `normalized_fwi.pt`: normalized diffusion-model training data, if retraining
- `model-300.pt`: pretrained DDPM checkpoint for manuscript reproduction

Recommended checkpoint:

```text
model-300.pt
SHA256: 0c63271365e20f32cbb5301510f5c47114afef4d3718eaed4812e9d9ae1dced0
```

## Main Reproduction Scripts

GeoFWI controlled tests:

```bash
python experiments/geofwi/run_case.py 9206 Layer
python experiments/geofwi/run_case.py 25265 Salt
python experiments/geofwi/run_case.py 48621 Faults
```

Computational cost profiling:

```bash
python experiments/geofwi/run_case_cost_profile.py 9206 Layer
```

SGDS initialization ablation:

```bash
python experiments/geofwi/run_sgds_init_ablation.py <case_output_dir> <index> <category>
```

Benchmark-scale experiments:

```bash
python experiments/benchmarks/marmousi/run_sgds_marmousi.py
python experiments/benchmarks/overthrust/run_sgds_overthrust.py
python experiments/benchmarks/sigbee2A/run_master_sgds_fwi.py
```

The benchmark scripts require the corresponding Marmousi, Overthrust, Sigsbee2A,
model files to be available locally. The benchmark directory contains a compact
subset of the core SGDS workflows rather than all exploratory sweeps and debug
scripts from the experiment machine.

## Data Availability

The GeoFWI dataset and associated benchmark code are publicly available through
Zenodo at <https://zenodo.org/records/17189530> and GitHub at
<https://github.com/aaspip/geofwi>. Benchmark models such as Marmousi,
Overthrust, Sigsbee2A, and BP should be obtained from their original sources and
used under their respective terms.

## Smoke Test

The source package can be checked with Python bytecode compilation:

```bash
python -m compileall -q SGDS_FWI_supplemental_code
```

This verifies that the Python files are syntactically valid. It does
not reproduce numerical results because the source zip intentionally excludes
large datasets and DDPM checkpoints.

## Example Figure

`docs/figures/example_geofwi_salt_case.jpg` is a small illustrative GeoFWI Salt
case output from the automated workflow. It is included to document the expected
style of reconstruction output and is not a model checkpoint or executable file.

The notebook `notebooks/geofwi_result_preview.ipynb` provides a self-running
one-case GeoFWI walkthrough. When the external data, checkpoint, and solver
environment are available, it runs or reuses the Salt case cost-profile results
for FWI, FWI+TV, MPGD, SDEdit, and full SGDS with SDEdit initialization,
regenerates all plots, and displays the individual and combined comparison
figures. On machines without the external data/checkpoint, it falls back to the
packaged PNG figures and reports the missing inputs.

The current package includes precomputed PNG plots in `demo_outputs/figures/`
for the GeoFWI Salt case `25265`, generated from the revised cost-profile
results. The figure named `06_sgds_with_sdedit_init.png` is the full SGDS result
with SDEdit initialization; `07_sgds_without_sdedit_init.png` is included only
as an ablation.

## Notes for Reviewers and Readers

To reproduce the manuscript-level numerical experiments, please obtain the
external data and pretrained checkpoint listed above, update paths in
`configs/config.yaml`, and run the relevant scripts under `experiments/`. The
source package itself has been prepared without binary executables.
