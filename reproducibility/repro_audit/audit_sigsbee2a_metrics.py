"""Recompute Sigsbee2A table metrics with the unified convention."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from metrics_standard import compute_metrics, load_array


ROOT = Path("/path/to/SGDS_FWI")
SIG = ROOT / "sigbee2A"


def maybe_transpose(arr, ref):
    arr = np.asarray(arr).squeeze()
    if arr.shape == ref.shape:
        return arr
    if arr.T.shape == ref.shape:
        return arr.T
    raise ValueError(f"Cannot orient {arr.shape} to {ref.shape}")


def main():
    ny, nx = 301, 801
    true = np.fromfile(ROOT / "sigsbee2A_resample.bin", dtype=np.float32).reshape((ny, nx), order="F") * 1000

    candidates = {
        "Initial smooth": 1 / gaussian_filter(1 / true, sigma=40),
        "FWI L2": maybe_transpose(load_array(SIG / "fwi_l2.pt"), true),
        "FWI L2+TV": maybe_transpose(load_array(SIG / "fwi_tv.pt"), true),
        "W2+TV seed": maybe_transpose(load_array(SIG / "sgds_w2_ls_final" / "w2_ls_prior.pt"), true),
        "Final SGDS-assisted": maybe_transpose(load_array(SIG / "summary_figs" / "v_final_sgds.pt"), true),
    }

    rows = []
    for method, arr in candidates.items():
        vals = compute_metrics(arr, true, auto_orient=False)
        rows.append({"method": method, **vals})

    out = SIG / "sigsbee2a_metrics_unified.json"
    with out.open("w") as f:
        json.dump(rows, f, indent=2)
    for r in rows:
        print(
            f"{r['method']}: PSNR={r['PSNR']:.2f}, SSIM={r['SSIM']:.4f}, "
            f"RMSE={r['RMSE']:.1f}, NRMSE={r['NRMSE']:.4f}, RelL2={r['RelL2']:.4f}"
        )
    print(out)


if __name__ == "__main__":
    main()

