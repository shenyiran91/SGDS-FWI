"""Run SGDS initialization ablation from an existing GeoFWI cost-profile case.

The ablation compares the existing full SGDS result, which uses an SDEdit
initialization before the FWI/Tweedie loop, against a no-init variant that
starts the same FWI/Tweedie loop directly from the FWI+TV seed.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import deepwave
import numpy as np
import torch
from deepwave import scalar
from scipy.ndimage import gaussian_filter
from scipy.signal import butter
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torchaudio.functional import biquad


def orient_to_reference(pred: np.ndarray, ref: np.ndarray) -> np.ndarray:
    candidates = []
    if pred.shape == ref.shape:
        candidates.append(pred)
    if pred.T.shape == ref.shape:
        candidates.append(pred.T)
    if not candidates:
        raise ValueError(f"No matching shape: pred={pred.shape}, ref={ref.shape}")
    return min(candidates, key=lambda x: float(np.mean((x - ref) ** 2)))


def metrics(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    pred = orient_to_reference(np.asarray(pred, dtype=np.float64), np.asarray(ref, dtype=np.float64))
    ref = np.asarray(ref, dtype=np.float64)
    diff = pred - ref
    rmse = math.sqrt(float(np.mean(diff ** 2)))
    ref_range = float(ref.max() - ref.min())
    ref_norm = math.sqrt(float(np.mean(ref ** 2)))
    return {
        "PSNR": float(peak_signal_noise_ratio(ref, pred, data_range=ref_range)),
        "SSIM": float(structural_similarity(ref, pred, data_range=ref_range)),
        "RMSE": rmse,
        "NRMSE": float(rmse / ref_range),
        "RelL2": float(rmse / ref_norm),
    }


def load_pt(path: Path) -> torch.Tensor:
    return torch.load(path, map_location="cpu")


def main() -> None:
    if len(sys.argv) != 4:
        print("Usage: python run_sgds_init_ablation.py <base_dir> <idx> <category>")
        sys.exit(1)

    base_dir = Path(sys.argv[1]).resolve()
    idx = int(sys.argv[2])
    category = sys.argv[3]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_id = os.environ.get("ABLATION_RUN_ID", time.strftime("%Y%m%d_%H%M%S"))

    gt_path = base_dir / f"gt_{category}_{idx}.pt"
    obs_path = base_dir / f"obs_{category}_{idx}.bin"
    seed_path = base_dir / f"fwitv_{category}_{idx}.pt"
    full_sgds_path = base_dir / f"sgds_{category}_{idx}.pt"
    noinit_path = base_dir / f"sgds_no_sdedit_init_{category}_{idx}.pt"

    if not gt_path.exists() or not obs_path.exists() or not seed_path.exists():
        raise FileNotFoundError(f"Missing required base files in {base_dir}")

    # Simulation parameters matching run_case.py
    dx = 10
    n_shots, n_sources_per_shot, d_source, first_source = 10, 1, 10, 0
    source_depth = 0.5
    n_receivers_per_shot, d_receiver, first_receiver = 100, 1, 0
    receiver_depth = 0
    freq, nt, dt = 25, 400, 0.004
    peak_time = 1.5 / freq

    source_locations = torch.zeros(n_shots, n_sources_per_shot, 2, dtype=torch.long, device=device)
    source_locations[..., 1] = source_depth
    source_locations[:, 0, 0] = torch.arange(n_shots, device=device) * d_source + first_source

    receiver_locations = torch.zeros(n_shots, n_receivers_per_shot, 2, dtype=torch.long, device=device)
    receiver_locations[..., 1] = receiver_depth
    receiver_locations[:, :, 0] = (
        torch.arange(n_receivers_per_shot, device=device) * d_receiver + first_receiver
    ).repeat(n_shots, 1)

    source_amplitudes = (
        deepwave.wavelets.ricker(freq, nt, dt, peak_time)
        .repeat(n_shots, n_sources_per_shot, 1)
        .to(device)
    )

    def taper(x: torch.Tensor) -> torch.Tensor:
        return deepwave.common.cosine_taper_end(x, 100)

    observed_data = taper(
        torch.from_file(str(obs_path), size=n_shots * n_receivers_per_shot * nt)
        .reshape(n_shots, n_receivers_per_shot, nt)
        .to(device)
    )

    class Model(torch.nn.Module):
        def __init__(self, initial: torch.Tensor, min_vel: float = 1500, max_vel: float = 4500):
            super().__init__()
            self.min_vel = min_vel
            self.max_vel = max_vel
            initial = torch.clamp(initial, min_vel + 1, max_vel - 1)
            self.model = torch.nn.Parameter(torch.logit((initial - min_vel) / (max_vel - min_vel)))

        def forward(self) -> torch.Tensor:
            return torch.sigmoid(self.model) * (self.max_vel - self.min_vel) + self.min_vel

    def run_fwi(v_init: torch.Tensor, save_path: Path, epochs: int = 5, label: str = "FWI") -> int:
        print(f"[{label}] running", flush=True)
        model = Model(v_init, 1500, 4500).to(device)
        closure_evals = 0
        for cutoff_freq in [10, 15, 20, 25]:
            sos = butter(6, cutoff_freq, fs=1 / dt, output="sos")
            sos = [torch.tensor(s).to(observed_data.dtype).to(device) for s in sos]

            def filt(x: torch.Tensor) -> torch.Tensor:
                return biquad(biquad(biquad(x, *sos[0]), *sos[1]), *sos[2])

            obs_filt = filt(observed_data)
            optimizer = torch.optim.LBFGS(model.parameters(), line_search_fn="strong_wolfe")
            loss_fn = torch.nn.MSELoss()
            for _ in range(epochs):

                def closure():
                    nonlocal closure_evals
                    closure_evals += 1
                    optimizer.zero_grad()
                    v_mod = model()
                    out = scalar(
                        v_mod,
                        dx,
                        dt,
                        source_amplitudes=source_amplitudes,
                        source_locations=source_locations,
                        receiver_locations=receiver_locations,
                        max_vel=4500,
                        pml_freq=freq,
                        time_pad_frac=0.2,
                    )
                    loss = 1e6 * loss_fn(filt(taper(out[-1])), obs_filt)
                    loss.backward()
                    return loss

                optimizer.step(closure)
        torch.save(model().detach().cpu().T, save_path)
        return closure_evals

    def run_diffusion(input_path: Path, output_path: Path, threshold: int) -> None:
        env = os.environ.copy()
        env["FWIMODE"] = "2"
        env["TRUE_NUM"] = str(idx)
        env["DIFFUSION_OUT_PATH"] = str(output_path)
        env["SDE_INPUT_PATCH"] = str(input_path)
        env["SDE_TIME_THRESHOLD"] = str(threshold)
        import subprocess

        subprocess.run(["python", "auto_eval.py"], env=env, cwd="/path/to/SGDS_FWI", check=True)

    schedule = [250, 200, 150, 100, 50, 20]
    noise_scale = 0.3
    fwi_epochs = 5
    prev_path = seed_path
    timings = []
    total_closures = 0

    t_all = time.perf_counter()
    for step_i, threshold in enumerate(schedule[1:], start=1):
        fwi_step_path = base_dir / f"noinit_sgds_fwi{step_i}_{category}_{idx}.pt"
        noisy_path = base_dir / f"noinit_sgds_noisy{step_i}_{category}_{idx}.pt"
        tw_path = noinit_path if step_i == len(schedule) - 1 else base_dir / f"noinit_sgds_tw{threshold}_{category}_{idx}.pt"

        t0 = time.perf_counter()
        v_prev = load_pt(prev_path).cpu().T.contiguous().to(device)
        closures = run_fwi(v_prev, fwi_step_path, epochs=fwi_epochs, label=f"noinit-SGDS-FWI-{step_i}")
        total_closures += closures
        timings.append({"stage": f"fwi_{step_i}", "seconds": time.perf_counter() - t0, "closures": closures})
        del v_prev
        torch.cuda.empty_cache()

        fwi_out = load_pt(fwi_step_path)
        fwi_norm = 2 * (fwi_out - 1500.0) / 3000.0 - 1
        eta = noise_scale * (threshold / schedule[0])
        noisy_vel = ((fwi_norm + torch.randn_like(fwi_norm) * eta + 1) / 2 * 3000.0 + 1500.0).clamp(1500, 4500)
        torch.save(noisy_vel, noisy_path)

        t0 = time.perf_counter()
        run_diffusion(noisy_path, tw_path, threshold)
        timings.append({"stage": f"tweedie_{threshold}", "seconds": time.perf_counter() - t0, "closures": 0})
        prev_path = tw_path

    total_seconds = time.perf_counter() - t_all
    ref = load_pt(gt_path).detach().cpu().numpy()
    rows = {}
    for label, path in {
        "FWI_TV_seed": seed_path,
        "SGDS_with_SDEdit_init": full_sgds_path,
        "SGDS_without_SDEdit_init": noinit_path,
    }.items():
        if path.exists():
            rows[label] = metrics(load_pt(path).detach().cpu().numpy(), ref)

    summary = {
        "run_id": run_id,
        "base_dir": str(base_dir),
        "idx": idx,
        "category": category,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "schedule": schedule,
        "noise_scale": noise_scale,
        "fwi_epochs": fwi_epochs,
        "timings": timings,
        "total_seconds": total_seconds,
        "fwi_closure_evals": total_closures,
        "estimated_pde_solves": 2 * n_shots * total_closures,
        "metrics": rows,
    }
    out_json = base_dir / f"sgds_init_ablation_{run_id}.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
