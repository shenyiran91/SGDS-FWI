"""Search Sigsbee2A .pt files for the table's W2+TV seed candidate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from metrics_standard import compute_metrics


ROOT = Path("/path/to/SGDS_FWI")
SIG = ROOT / "sigbee2A"


def load_candidate(path: Path):
    obj = torch.load(path, map_location="cpu")
    arrays = []
    if hasattr(obj, "detach"):
        arrays.append(obj.detach().cpu().numpy())
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if hasattr(v, "detach"):
                arrays.append(v.detach().cpu().numpy())
    return arrays


def main():
    ny, nx = 301, 801
    true = np.fromfile(ROOT / "sigsbee2A_resample.bin", dtype=np.float32).reshape((ny, nx), order="F") * 1000

    hits = []
    for path in SIG.rglob("*.pt"):
        try:
            arrays = load_candidate(path)
        except Exception:
            continue
        for i, arr in enumerate(arrays):
            arr = np.asarray(arr).squeeze()
            if arr.shape not in {true.shape, true.T.shape}:
                continue
            if arr.T.shape == true.shape and arr.shape != true.shape:
                arr = arr.T
            try:
                m = compute_metrics(arr, true, auto_orient=False)
            except Exception:
                continue
            # Candidate near manuscript W2+TV seed: PSNR 13.74, SSIM 0.2431, RMSE 632.0.
            score = abs(m["PSNR"] - 13.74) + 5 * abs(m["SSIM"] - 0.2431) + abs(m["RMSE"] - 632.0) / 100
            hits.append((score, str(path), i, m))

    for score, path, i, m in sorted(hits, key=lambda x: x[0])[:30]:
        print(
            f"score={score:.4f} idx={i} PSNR={m['PSNR']:.2f} SSIM={m['SSIM']:.4f} "
            f"RMSE={m['RMSE']:.1f} NRMSE={m['NRMSE']:.4f} RelL2={m['RelL2']:.4f} path={path}"
        )


if __name__ == "__main__":
    main()

