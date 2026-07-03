# Pretrained DDPM Checkpoints

The SGDS, SDEdit, Tweedie, and MPGD experiments require a pretrained DDPM model.
The checkpoint files are not included in this repository because they are large
binary model-weight files. They should be provided separately through a stable
archival link or obtained from the corresponding author upon reasonable request.

## Recommended Checkpoint for Manuscript Reproduction

| File | Approx. size | SHA256 |
|---|---:|---|
| `model-300.pt` | 424 MB | `0c63271365e20f32cbb5301510f5c47114afef4d3718eaed4812e9d9ae1dced0` |

## Additional Available Checkpoints

| File | Approx. size | SHA256 |
|---|---:|---|
| `model-350.pt` | 424 MB | `401627117cbe7f77c1fc7792c68758b72312b2e5d461dccde0f0776dc09c1a68` |
| `model-400.pt` | 424 MB | `46e848d57e2080fc1e541c8062661a642aa133b5b9af8edb8c265b5e073ed622` |

## Placement

By default, the scripts load checkpoint number 300 through the diffusion trainer
using the configured results/checkpoint directory. When reproducing the
experiments on a new machine, either:

1. place `model-300.pt` in the configured checkpoint/results directory expected
   by `configs/config.yaml`; or
2. update the relevant paths in `configs/config.yaml` and the experiment scripts.

Do not rename this checkpoint to `model.pt` unless you also modify the trainer
loading logic. The diffusion trainer expects the numbered filename pattern
`model-{checkpoint_number}.pt`; with `CHECKPOINT_NUM=300`, the expected filename
is `model-300.pt`.

The code package itself contains no binary executables.
