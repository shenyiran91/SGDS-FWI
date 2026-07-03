"""
run_case.py — Automated FWI Pipeline with Diffusion Prior (SGDS)

Usage:
    python run_case.py <index> <category>
    
    index:    sample index from the OpenFWI dataset
    category: one of 'Layer', 'Salt', 'Faults', 'Fault'

Pipeline:
    1. Generate observed seismic data from ground truth
    2. FWI (L2 loss only)
    3. FWI + TV regularization
    4. MPGD (diffusion-guided)
    5. SDEdit (diffusion prior initialization)
    6. SGDS (Split Gibbs Diffusion Scheme)
       — SDEdit init → [FWI → noise → Tweedie]×K
    7. Save summary plot
"""

import os
import sys
import torch
import numpy as np
import subprocess
import time
import json
import csv
from contextlib import contextmanager
from scipy.ndimage import gaussian_filter
from scipy.signal import butter
from torchaudio.functional import biquad
import deepwave
from deepwave import scalar


def run_automation(idx, category):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"==========================================")
    print(f"Running FWI Pipeline: index={idx}, category={category}")
    print(f"==========================================")

    run_id = os.environ.get('COST_PROFILE_RUN_ID', time.strftime('%Y%m%d_%H%M%S'))
    # --- Paths ---
    out_dir = os.path.join('/path/to/SGDS_FWI/cost_profile_results',
                           f'{run_id}_{category}_{idx}')
    os.makedirs(out_dir, exist_ok=True)
    timings = []
    metadata = {
        'run_id': run_id,
        'index': idx,
        'category': category,
        'device': str(device),
        'cuda_available': torch.cuda.is_available(),
        'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
        'output_dir': out_dir,
    }

    @contextmanager
    def timed_step(name, method, fwi_epochs=0, diffusion_calls=0, notes=''):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        record = {
            'stage': name,
            'method': method,
            'fwi_epochs': fwi_epochs,
            'diffusion_calls': diffusion_calls,
            'notes': notes,
            'fwi_closure_evals': 0,
            'estimated_pde_solves': 0,
            'wall_time_sec': None,
            'gpu_hours_single_gpu': None,
            'peak_mem_mb_main_process': None,
        }
        try:
            yield record
        finally:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            record['wall_time_sec'] = t1 - t0
            record['gpu_hours_single_gpu'] = record['wall_time_sec'] / 3600.0 if torch.cuda.is_available() else 0.0
            if torch.cuda.is_available():
                record['peak_mem_mb_main_process'] = torch.cuda.max_memory_allocated() / (1024 ** 2)
            timings.append(record)
            print(f"[COST] {method}/{name}: {record['wall_time_sec']:.2f}s, "
                  f"closures={record['fwi_closure_evals']}, "
                  f"pde_est={record['estimated_pde_solves']}, "
                  f"diff_calls={record['diffusion_calls']}")

    def write_cost_files():
        json_path = os.path.join(out_dir, 'cost_profile.json')
        csv_path = os.path.join(out_dir, 'cost_profile.csv')
        with open(json_path, 'w') as f:
            json.dump({'metadata': metadata, 'timings': timings}, f, indent=2)
        if timings:
            fieldnames = list(timings[0].keys())
            with open(csv_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(timings)
        print(f"[COST] Wrote {json_path}")
        print(f"[COST] Wrote {csv_path}")

    gt_path     = os.path.join(out_dir, f'gt_{category}_{idx}.pt')
    obs_path    = os.path.join(out_dir, f'obs_{category}_{idx}.bin')
    fwi_path    = os.path.join(out_dir, f'fwi_{category}_{idx}.pt')
    fwitv_path  = os.path.join(out_dir, f'fwitv_{category}_{idx}.pt')
    mpgd_path   = os.path.join(out_dir, f'mpgd_{category}_{idx}.pt')
    sdedit_path = os.path.join(out_dir, f'sdedit_{category}_{idx}.pt')
    sgds_path   = os.path.join(out_dir, f'sgds_{category}_{idx}.pt')

    # --- Load ground truth ---
    geofwi = np.load('/path/to/GeoFWI_data/geofwi.npy')
    v_true_np = geofwi[idx, :, :]
    v_true = torch.tensor(v_true_np).cpu().T
    torch.save(v_true, gt_path)
    v = torch.tensor(v_true_np).T.to(device)

    # --- Simulation parameters ---
    ny, nx, dx = 100, 100, 10
    n_shots, n_sources_per_shot, d_source, first_source = 10, 1, 10, 0
    source_depth = 0.5
    n_receivers_per_shot, d_receiver, first_receiver = 100, 1, 0
    receiver_depth = 0
    freq, nt, dt = 25, 400, 0.004
    peak_time = 1.5 / freq

    source_locations = torch.zeros(n_shots, n_sources_per_shot, 2, dtype=torch.long, device=device)
    source_locations[..., 1] = source_depth
    source_locations[:, 0, 0] = torch.arange(n_shots) * d_source + first_source

    receiver_locations = torch.zeros(n_shots, n_receivers_per_shot, 2, dtype=torch.long, device=device)
    receiver_locations[..., 1] = receiver_depth
    receiver_locations[:, :, 0] = (
        torch.arange(n_receivers_per_shot) * d_receiver + first_receiver
    ).repeat(n_shots, 1)

    source_amplitudes = (
        deepwave.wavelets.ricker(freq, nt, dt, peak_time)
        .repeat(n_shots, n_sources_per_shot, 1).to(device)
    )

    # --- 1. Generate observed data ---
    print(f"[{category}-{idx}] 1. Generating observed data...")
    if not os.path.exists(obs_path):
        out = scalar(v, dx, dt,
                     source_amplitudes=source_amplitudes,
                     source_locations=source_locations,
                     receiver_locations=receiver_locations,
                     accuracy=8, pml_freq=freq)
        out[-1].cpu().numpy().tofile(obs_path)

    observed_data = (
        torch.from_file(obs_path, size=n_shots * n_receivers_per_shot * nt)
        .reshape(n_shots, n_receivers_per_shot, nt).to(device)
    )

    # --- Helper functions ---
    def taper(x):
        return deepwave.common.cosine_taper_end(x, 100)

    def total_variation(tensor):
        return (torch.abs(tensor[1:, :] - tensor[:-1, :]).sum() +
                torch.abs(tensor[:, 1:] - tensor[:, :-1]).sum())

    class Model(torch.nn.Module):
        def __init__(self, initial, min_vel=1500, max_vel=4500):
            super().__init__()
            self.min_vel = min_vel
            self.max_vel = max_vel
            self.model = torch.nn.Parameter(
                torch.logit((initial - min_vel) / (max_vel - min_vel))
            )
        def forward(self):
            return torch.sigmoid(self.model) * (self.max_vel - self.min_vel) + self.min_vel

    observed_data = taper(observed_data)

    def run_fwi(v_init, save_path, use_tv=False, tv_weight=1e-5, epochs=10, label="FWI"):
        """Run multi-scale FWI with L-BFGS optimizer."""
        print(f"  [{label}] Running...")
        model = Model(v_init, 1500, 4500).to(device)
        closure_evals = 0
        for cutoff_freq in [10, 15, 20, 25]:
            sos = butter(6, cutoff_freq, fs=1/dt, output='sos')
            sos = [torch.tensor(s).to(observed_data.dtype).to(device) for s in sos]
            def filt(x):
                return biquad(biquad(biquad(x, *sos[0]), *sos[1]), *sos[2])
            obs_filt = filt(observed_data)
            optimizer = torch.optim.LBFGS(model.parameters(), line_search_fn='strong_wolfe')
            loss_fn = torch.nn.MSELoss()
            for _ in range(epochs):
                def closure():
                    nonlocal closure_evals
                    closure_evals += 1
                    optimizer.zero_grad()
                    v_mod = model()
                    out = scalar(v_mod, dx, dt,
                                 source_amplitudes=source_amplitudes,
                                 source_locations=source_locations,
                                 receiver_locations=receiver_locations,
                                 max_vel=4500, pml_freq=freq, time_pad_frac=0.2)
                    loss = 1e6 * loss_fn(filt(taper(out[-1])), obs_filt)
                    if use_tv:
                        loss = loss + tv_weight * total_variation(v_mod)
                    loss.backward()
                    return loss
                optimizer.step(closure)
        torch.save(model().detach().cpu().T, save_path)
        print(f"  [{label}] Saved to {save_path}")
        return closure_evals

    v_init_smooth = torch.tensor(
        1 / gaussian_filter(1 / v_true.numpy(), 20)
    ).to(device).clone()

    # --- 2. FWI (L2) ---
    print(f"[{category}-{idx}] 2. FWI (L2)...")
    with timed_step('full_run', 'FWI_L2', fwi_epochs=10) as rec:
        rec['fwi_closure_evals'] = run_fwi(v_init_smooth, fwi_path, use_tv=False, label="FWI-L2")
        rec['estimated_pde_solves'] = 2 * n_shots * rec['fwi_closure_evals']

    # --- 3. FWI + TV ---
    print(f"[{category}-{idx}] 3. FWI + TV...")
    with timed_step('full_run', 'FWI_TV', fwi_epochs=10) as rec:
        rec['fwi_closure_evals'] = run_fwi(v_init_smooth, fwitv_path, use_tv=True, tv_weight=1e-5, label="FWI-TV")
        rec['estimated_pde_solves'] = 2 * n_shots * rec['fwi_closure_evals']

    # Free GPU memory before diffusion subprocesses
    del v, source_amplitudes, source_locations, receiver_locations, observed_data, v_init_smooth
    torch.cuda.empty_cache()

    # --- 4. MPGD ---
    print(f"[{category}-{idx}] 4. MPGD...")
    with timed_step('full_run', 'MPGD', diffusion_calls=1,
                    notes='auto_eval.py FWIMODE=4; inner PDE calls are not separately instrumented') as rec:
        env = os.environ.copy()
        env['FWIMODE'] = '4'
        env['TRUE_NUM'] = str(idx)
        env['DIFFUSION_OUT_PATH'] = mpgd_path
        subprocess.run(["python", "auto_eval.py"], env=env, cwd="/path/to/SGDS_FWI", check=True)

    # --- Helper: recreate simulation variables (for SGDS FWI steps) ---
    def create_sim_vars():
        torch.cuda.empty_cache()
        sa = (deepwave.wavelets.ricker(freq, nt, dt, peak_time)
              .repeat(n_shots, n_sources_per_shot, 1).to(device))
        sl = torch.zeros(n_shots, n_sources_per_shot, 2, dtype=torch.long, device=device)
        sl[..., 1] = source_depth
        sl[:, 0, 0] = torch.arange(n_shots) * d_source + first_source
        rl = torch.zeros(n_shots, n_receivers_per_shot, 2, dtype=torch.long, device=device)
        rl[..., 1] = receiver_depth
        rl[:, :, 0] = (torch.arange(n_receivers_per_shot) * d_receiver + first_receiver
                        ).repeat(n_shots, 1)
        od = taper(torch.from_file(obs_path, size=n_shots * n_receivers_per_shot * nt)
                   .reshape(n_shots, n_receivers_per_shot, nt).to(device))
        return sa, sl, rl, od

    def run_diffusion(input_path, output_path, threshold, mode='sdedit'):
        """Run diffusion model. mode='sdedit' (full reverse) or 'tweedie' (single-step)."""
        torch.cuda.empty_cache()
        env = os.environ.copy()
        env['FWIMODE'] = '3' if mode == 'sdedit' else '2'
        env['TRUE_NUM'] = str(idx)
        env['DIFFUSION_OUT_PATH'] = output_path
        env['SDE_INPUT_PATCH'] = input_path
        env['SDE_TIME_THRESHOLD'] = str(threshold)
        subprocess.run(["python", "auto_eval.py"], env=env, cwd="/path/to/SGDS_FWI", check=True)

    # --- 5. SDEdit (standalone method, fixed at t=250) ---
    print(f"[{category}-{idx}] 5. SDEdit(t=250) on FWI+TV...")
    with timed_step('full_run', 'SDEdit', diffusion_calls=1,
                    notes='SDEdit from FWI+TV seed at t=250') as rec:
        run_diffusion(fwitv_path, sdedit_path, threshold=250, mode='sdedit')

    # --- 6. SGDS: SDEdit(σ₁) init → [FWI → noise → Tweedie]×K ---
    # SGDS parameters
    sgds_t_start = int(os.environ.get('SGDS_T_START', '250'))
    schedule = list(range(sgds_t_start, 0, -50))
    if 20 not in schedule:
        schedule.append(20)
    schedule.sort(reverse=True)
    noise_scale = float(os.environ.get('SGDS_NOISE_SCALE', '0.3'))
    fwi_epochs = int(os.environ.get('SGDS_FWI_EPOCHS', '5'))

    # SDEdit initialization at t=σ₁ (matches schedule start)
    sgds_init_path = os.path.join(out_dir, f'sgds_init{sgds_t_start}_{category}_{idx}.pt')
    print(f"[{category}-{idx}] 6. SGDS init: SDEdit(t={sgds_t_start}) on FWI+TV...")
    sgds_total_closures = 0
    sgds_diffusion_calls = 0
    with timed_step('initial_sdedit', 'SGDS', diffusion_calls=1,
                    notes=f'SGDS initialization at t={sgds_t_start}') as rec:
        run_diffusion(fwitv_path, sgds_init_path, threshold=sgds_t_start, mode='sdedit')
        sgds_diffusion_calls += 1

    print(f"[{category}-{idx}]    schedule={schedule}, α={noise_scale}, FWI epochs={fwi_epochs}")

    prev_path = sgds_init_path  # start from SDEdit(σ₁) output

    for step_i, threshold in enumerate(schedule[1:], start=1):
        # 6a. FWI step
        fwi_step_path = os.path.join(out_dir, f'sgds_fwi{step_i}_{category}_{idx}.pt')
        print(f"  Step {step_i}a: FWI...")
        with timed_step(f'fwi_step_{step_i}', 'SGDS', fwi_epochs=fwi_epochs) as rec:
            source_amplitudes, source_locations, receiver_locations, observed_data = create_sim_vars()
            v_prev = torch.load(prev_path).cpu().T.contiguous().to(device)
            v_prev = torch.clamp(v_prev, min=1501, max=4499)
            rec['fwi_closure_evals'] = run_fwi(v_prev, fwi_step_path, use_tv=False, epochs=fwi_epochs,
                                                label=f"SGDS-FWI-{step_i}")
            rec['estimated_pde_solves'] = 2 * n_shots * rec['fwi_closure_evals']
            sgds_total_closures += rec['fwi_closure_evals']
            del v_prev, source_amplitudes, source_locations, receiver_locations, observed_data
            torch.cuda.empty_cache()

        # 6b. Add exploration noise
        noisy_path = os.path.join(out_dir, f'sgds_noisy{step_i}_{category}_{idx}.pt')
        fwi_out = torch.load(fwi_step_path)
        fwi_norm = 2 * (fwi_out - 1500.0) / 3000.0 - 1  # normalize to [-1, 1]
        eta = noise_scale * (threshold / schedule[0])     # decaying noise
        noise = torch.randn_like(fwi_norm) * eta
        noisy_vel = ((fwi_norm + noise + 1) / 2 * 3000.0 + 1500.0).clamp(1500, 4500)
        torch.save(noisy_vel, noisy_path)
        print(f"  Step {step_i}: Added noise (η={eta:.3f})")

        # 6c. Tweedie denoising
        is_last = (step_i == len(schedule) - 1)
        tw_path = sgds_path if is_last else os.path.join(
            out_dir, f'sgds_tw{threshold}_{category}_{idx}.pt')
        print(f"  Step {step_i}b: Tweedie(t={threshold}){' (FINAL)' if is_last else ''}")
        with timed_step(f'tweedie_step_{step_i}_t{threshold}', 'SGDS', diffusion_calls=1,
                        notes=f'Tweedie denoising at t={threshold}') as rec:
            run_diffusion(noisy_path, tw_path, threshold=threshold, mode='tweedie')
            sgds_diffusion_calls += 1

        prev_path = tw_path

    timings.append({
        'stage': 'aggregate',
        'method': 'SGDS',
        'fwi_epochs': fwi_epochs,
        'diffusion_calls': sgds_diffusion_calls,
        'notes': f'schedule={schedule}, noise_scale={noise_scale}',
        'fwi_closure_evals': sgds_total_closures,
        'estimated_pde_solves': 2 * n_shots * sgds_total_closures,
        'wall_time_sec': sum(r['wall_time_sec'] for r in timings
                             if r['method'] == 'SGDS' and r['stage'] != 'aggregate'),
        'gpu_hours_single_gpu': sum(r['gpu_hours_single_gpu'] for r in timings
                                    if r['method'] == 'SGDS' and r['stage'] != 'aggregate'),
        'peak_mem_mb_main_process': max([r['peak_mem_mb_main_process'] or 0 for r in timings
                                         if r['method'] == 'SGDS' and r['stage'] != 'aggregate'] or [0]),
    })

    # Cleanup intermediate files (keep only final results for plotting)
    import glob
    for pattern in [f'sgds_fwi*_{category}_{idx}.pt',
                    f'sgds_noisy*_{category}_{idx}.pt',
                    f'sgds_tw*_{category}_{idx}.pt',
                    f'sgds_init*_{category}_{idx}.pt']:
        for f in glob.glob(os.path.join(out_dir, pattern)):
            os.remove(f)
    print(f"[{category}-{idx}]    Cleaned up intermediate files")

    # --- 7. Summary plot ---
    print(f"[{category}-{idx}] 7. Generating summary plot...")
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    methods = ['gt', 'fwi', 'fwitv', 'mpgd', 'sdedit', 'sgds']
    titles  = ['Ground Truth', 'FWI', 'FWI+TV', 'MPGD', 'SDEdit', 'SGDS']
    paths   = [gt_path, fwi_path, fwitv_path, mpgd_path, sdedit_path, sgds_path]

    fig, axes = plt.subplots(1, len(titles), figsize=(len(titles) * 3, 3))
    for i, (ax, title, p) in enumerate(zip(axes, titles, paths)):
        if os.path.exists(p):
            data = torch.load(p).cpu().detach().numpy()
            if title == 'Ground Truth':
                data = data.T
        else:
            data = np.zeros((100, 100))
        im = ax.imshow(data, aspect='auto', vmin=1500, vmax=4500, cmap='jet')
        ax.set_title(title, fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])

    fig.colorbar(im, ax=axes.tolist(), shrink=0.8)
    plot_path = os.path.join(out_dir, f'summary_{category}_{idx}.jpg')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[{category}-{idx}] Summary plot: {plot_path}")
    print(f"[{category}-{idx}] Done!")
    write_cost_files()


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("Usage: python run_case.py <index> <category>")
        print("  index:    sample index from OpenFWI dataset")
        print("  category: Layer, Salt, Faults, Fault")
        print("")
        print("Environment variables:")
        print("  SGDS_T_START=250     starting noise level (default: 250)")
        print("  SGDS_NOISE_SCALE=0.3 exploration noise scale (default: 0.3)")
        print("  SGDS_FWI_EPOCHS=5    FWI epochs per step (default: 5)")
        sys.exit(1)

    idx = int(sys.argv[1])
    cat = sys.argv[2]
    run_automation(idx, cat)
