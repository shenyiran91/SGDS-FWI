import json
import math
import os
from collections import defaultdict

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


ROOT = "/path/to/SGDS_FWI/automation_results"
METHOD_FILES = {
    "FWI L2": "fwi",
    "FWI+TV": "fwitv",
    "MPGD": "mpgd",
    "SDEdit": "sdedit",
    "SGDS": "sgds",
}

CATEGORY_ALIASES = {
    "Faults": "Fault",
}


def load_array(path):
    arr = torch.load(path, map_location="cpu")
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    arr = np.asarray(arr).squeeze().astype(np.float64)
    return arr


def orient(pred, target):
    candidates = [pred]
    if pred.T.shape == target.shape:
        candidates.append(pred.T)
    candidates = [c for c in candidates if c.shape == target.shape]
    if not candidates:
        raise ValueError(f"No orientation matches target {target.shape}; pred {pred.shape}")
    return min(candidates, key=lambda c: float(np.mean((c - target) ** 2)))


def metrics(pred, target):
    pred = orient(pred, target)
    data_range = float(target.max() - target.min())
    mse = float(np.mean((pred - target) ** 2))
    rel_l2 = math.sqrt(mse) / math.sqrt(float(np.mean(target ** 2)))
    return {
        "PSNR": float(peak_signal_noise_ratio(target, pred, data_range=data_range)),
        "SSIM": float(structural_similarity(target, pred, data_range=data_range)),
        "RelL2": float(rel_l2),
    }


def discover_cases():
    cases = []
    for name in os.listdir(ROOT):
        if not name.startswith("gt_") or not name.endswith(".pt"):
            continue
        stem = name[3:-3]
        parts = stem.split("_")
        if len(parts) < 2:
            continue
        raw_category = "_".join(parts[:-1])
        category = CATEGORY_ALIASES.get(raw_category, raw_category)
        index = parts[-1]
        paths = {"GT": os.path.join(ROOT, name)}
        complete = True
        for label, prefix in METHOD_FILES.items():
            p = os.path.join(ROOT, f"{prefix}_{raw_category}_{index}.pt")
            if not os.path.exists(p):
                complete = False
                break
            paths[label] = p
        if complete:
            cases.append((category, index, paths))
    return sorted(cases, key=lambda x: (x[0], int(x[1]) if x[1].isdigit() else x[1]))


def main():
    rows = []
    for category, index, paths in discover_cases():
        target = load_array(paths["GT"])
        for method in METHOD_FILES:
            vals = metrics(load_array(paths[method]), target)
            rows.append({"category": category, "index": index, "method": method, **vals})

    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["category"], row["method"])].append(row)
        grouped[("All", row["method"])].append(row)

    summary = []
    for (category, method), items in sorted(grouped.items()):
        entry = {"category": category, "method": method, "n": len(items)}
        for key in ["PSNR", "SSIM", "RelL2"]:
            vals = np.array([r[key] for r in items], dtype=float)
            entry[f"{key}_mean"] = float(vals.mean())
            entry[f"{key}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        summary.append(entry)

    out_csv = os.path.join(ROOT, "geofwi_reviewer3_stats_oriented_all_complete.csv")
    out_json = os.path.join(ROOT, "geofwi_reviewer3_stats_oriented_all_complete.json")
    with open(out_csv, "w") as f:
        f.write("category,method,n,PSNR_mean,PSNR_std,SSIM_mean,SSIM_std,RelL2_mean,RelL2_std\n")
        for r in summary:
            f.write(
                f"{r['category']},{r['method']},{r['n']},"
                f"{r['PSNR_mean']:.6f},{r['PSNR_std']:.6f},"
                f"{r['SSIM_mean']:.6f},{r['SSIM_std']:.6f},"
                f"{r['RelL2_mean']:.6f},{r['RelL2_std']:.6f}\n"
            )
    with open(out_json, "w") as f:
        json.dump({"rows": rows, "summary": summary}, f, indent=2)
    print(f"cases={len(discover_cases())}")
    print(out_csv)
    print(out_json)


if __name__ == "__main__":
    main()
