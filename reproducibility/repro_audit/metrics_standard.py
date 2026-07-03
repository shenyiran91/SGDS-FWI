"""Unified reconstruction metrics for the SGDS-FWI revision audit.

Metric convention:
- Inputs are physical velocity arrays in m/s unless explicitly noted.
- PSNR and SSIM use the reference model range, max(gt) - min(gt), as data_range.
- RMSE is reported in m/s.
- NRMSE is RMSE divided by max(gt) - min(gt).
- RelL2 is ||pred - gt||_2 / ||gt||_2 over all grid points.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict

import numpy as np


def _try_torch_load(path: Path) -> Any:
    import torch

    return torch.load(str(path), map_location="cpu")


def load_array(path: str | Path) -> np.ndarray:
    """Load common result-array formats and return a squeezed float64 array."""
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".npy":
        arr = np.load(path, allow_pickle=False)
    elif suffix == ".npz":
        data = np.load(path, allow_pickle=False)
        key = data.files[0]
        arr = data[key]
    elif suffix in {".pt", ".pth"}:
        arr = _try_torch_load(path)
    else:
        raise ValueError(f"Unsupported array format: {path}")

    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    return np.asarray(arr).squeeze().astype(np.float64)


def orient_to_reference(pred: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Choose pred or pred.T if needed, using lower MSE to the reference."""
    pred = np.asarray(pred).squeeze()
    ref = np.asarray(ref).squeeze()
    candidates = []
    if pred.shape == ref.shape:
        candidates.append(pred)
    if pred.T.shape == ref.shape:
        candidates.append(pred.T)
    if not candidates:
        raise ValueError(f"No orientation matches reference: pred={pred.shape}, ref={ref.shape}")
    return min(candidates, key=lambda x: float(np.mean((x - ref) ** 2)))


def compute_metrics(pred: np.ndarray, ref: np.ndarray, *, auto_orient: bool = True) -> Dict[str, float]:
    """Compute the unified metric set."""
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    pred = np.asarray(pred).squeeze().astype(np.float64)
    ref = np.asarray(ref).squeeze().astype(np.float64)
    if auto_orient:
        pred = orient_to_reference(pred, ref)

    diff = pred - ref
    mse = float(np.mean(diff ** 2))
    rmse = math.sqrt(mse)
    ref_range = float(ref.max() - ref.min())
    ref_norm = math.sqrt(float(np.mean(ref ** 2)))

    return {
        "PSNR": float(peak_signal_noise_ratio(ref, pred, data_range=ref_range)),
        "SSIM": float(structural_similarity(ref, pred, data_range=ref_range)),
        "RMSE": float(rmse),
        "NRMSE": float(rmse / ref_range) if ref_range else float("nan"),
        "RelL2": float(rmse / ref_norm) if ref_norm else float("nan"),
        "range": ref_range,
    }

