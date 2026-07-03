"""Recompute GeoFWI 18-case metrics from saved automation results.

Run on the authors compute environment after activating the environment that has torch/skimage:

    python audit_geofwi_automation.py \
      --root /path/to/SGDS_FWI/automation_results \
      --out /path/to/SGDS_FWI/repro_audit/geofwi_metrics_recomputed
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from metrics_standard import compute_metrics, load_array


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


def discover_cases(root: Path):
    cases = []
    for gt_path in sorted(root.glob("gt_*.pt")):
        stem = gt_path.stem[3:]
        parts = stem.split("_")
        if len(parts) < 2:
            continue
        raw_category = "_".join(parts[:-1])
        category = CATEGORY_ALIASES.get(raw_category, raw_category)
        index = parts[-1]
        paths = {"GT": gt_path}
        for label, prefix in METHOD_FILES.items():
            p = root / f"{prefix}_{raw_category}_{index}.pt"
            if not p.exists():
                break
            paths[label] = p
        else:
            cases.append((category, index, paths))
    return cases


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["category"], row["method"])].append(row)
        grouped[("All", row["method"])].append(row)

    summary = []
    for (category, method), items in sorted(grouped.items()):
        entry = {"category": category, "method": method, "n": len(items)}
        for key in ["PSNR", "SSIM", "RMSE", "NRMSE", "RelL2"]:
            vals = np.array([r[key] for r in items], dtype=float)
            entry[f"{key}_mean"] = float(vals.mean())
            entry[f"{key}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        summary.append(entry)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/path/to/SGDS_FWI/automation_results")
    parser.add_argument("--out", default="/path/to/SGDS_FWI/repro_audit/geofwi_metrics_recomputed")
    args = parser.parse_args()

    root = Path(args.root)
    out_prefix = Path(args.out)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    cases = discover_cases(root)
    for category, index, paths in cases:
        gt = load_array(paths["GT"])
        for method in METHOD_FILES:
            vals = compute_metrics(load_array(paths[method]), gt)
            rows.append({"category": category, "index": index, "method": method, **vals})

    summary = summarize(rows)

    rows_csv = out_prefix.with_suffix(".per_case.csv")
    summary_csv = out_prefix.with_suffix(".summary.csv")
    json_path = out_prefix.with_suffix(".json")

    with rows_csv.open("w", newline="") as f:
        fields = ["category", "index", "method", "PSNR", "SSIM", "RMSE", "NRMSE", "RelL2", "range"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    with summary_csv.open("w", newline="") as f:
        fields = [
            "category", "method", "n",
            "PSNR_mean", "PSNR_std", "SSIM_mean", "SSIM_std",
            "RMSE_mean", "RMSE_std", "NRMSE_mean", "NRMSE_std",
            "RelL2_mean", "RelL2_std",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)

    with json_path.open("w") as f:
        json.dump({"cases": len(cases), "rows": rows, "summary": summary}, f, indent=2)

    print(f"complete_cases={len(cases)}")
    print(rows_csv)
    print(summary_csv)
    print(json_path)


if __name__ == "__main__":
    main()

