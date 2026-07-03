# Precomputed GeoFWI Demo Outputs

This folder contains PNG plots generated from an existing GeoFWI Salt case.

Case:

- Category: `Salt`
- Index: `25265`
- Source result directory:
  `/path/to/SGDS_FWI/cost_profile_results/geofwi_salt_25265_full5_20260626_Salt_25265`

Included figures:

- `figures/01_ground_truth.png`
- `figures/02_fwi.png`
- `figures/03_fwitv.png`
- `figures/04_mpgd.png`
- `figures/05_sdedit.png`
- `figures/06_sgds_with_sdedit_init.png`
- `figures/07_sgds_without_sdedit_init.png`
- `figures/combined_Salt_25265.png`
- `figures/combined_with_ablation_Salt_25265.png`

The full SGDS figure uses `sgds_Salt_25265.pt`, which corresponds to SGDS with
SDEdit initialization. The no-SDEdit initialization ablation is shown separately
using `sgds_no_sdedit_init_Salt_25265.pt`. The corresponding `.pt` result
tensors are not included in this repository to keep the code package
source-oriented and lightweight.
