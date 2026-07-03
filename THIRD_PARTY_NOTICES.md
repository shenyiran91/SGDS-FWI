# Third-Party Materials and Dependencies

This supplemental repository contains source code written for the SGDS-FWI
study, together with references to open-source software libraries and public
benchmark data/models used by the experiments.

## Software Dependencies

The code depends on standard scientific Python and machine-learning packages,
including PyTorch, Deepwave, NumPy, SciPy, Matplotlib, Hydra/OmegaConf,
einops, ema-pytorch, accelerate, tqdm, and Pillow. These dependencies are not
vendored in this zip file and should be installed from their official package
repositories under their respective licenses.

## Diffusion Model Code

The `src/denoising_diffusion_pytorch/` directory contains diffusion-model code
used and adapted for the SGDS-FWI experiments. It is distributed in this
repository under the repository license and should be used together with the
dependency and license information in `requirements.txt` and `LICENSE`.

## External Datasets and Benchmark Models

The experiments refer to public or standard seismic velocity models and datasets,
including GeoFWI/OpenFWI-style synthetic models and benchmark models such as
Marmousi, Overthrust, Sigsbee2A, and BP. These datasets/models are not bundled
in this supplemental code package except for one small illustrative JPEG output
figure in `docs/figures/`.

Users who reproduce the experiments should obtain the external datasets and
models from their original sources and follow the licenses, terms of use, and
citation requirements associated with those materials.

## Excluded Files

This repository intentionally excludes pretrained model checkpoints, generated
tensor files, large NumPy arrays, observed-data binaries, and compiled binary
executables.
