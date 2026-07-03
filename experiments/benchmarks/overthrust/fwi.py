"""
Overthrust FWI baseline: generate observed data + run FWI (L2) and FWI (L2+TV).
Adapted from the Overthrust_model.ipynb notebook.
"""
import numpy as np
import torch
from torchaudio.functional import biquad
from scipy.ndimage import gaussian_filter
from scipy.signal import butter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import deepwave
from deepwave import scalar

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================
# Overthrust model parameters
# ============================================================
ny = 187
nx = 801
n_water = 13
dx = 15.0  # grid spacing in meters

# Acquisition
n_shots = 40
n_sources_per_shot = 1
d_source = 20          # 40*20=780, covers 0-780 of 801
first_source = 0
source_depth = 0

n_receivers_per_shot = 801  # cover entire model width
d_receiver = 1
first_receiver = 0
receiver_depth = 0

nt = 1000
dt = 0.003
pml_width = [10, 10, 0, 10]

vel_min = 2300.0
vel_max = 6100.0

# ============================================================
# Load true model
# ============================================================
data_path = '/path/to/SGDS_FWI/overthrust/overthrust2D'
model_true = np.fromfile(data_path, dtype=np.float32)
v_true = torch.from_numpy(model_true.reshape(nx, ny)).contiguous().float()
print(f"True model: {v_true.shape}, range [{v_true.min():.0f}, {v_true.max():.0f}] m/s", flush=True)

# ============================================================
# Load wavelet
# ============================================================
wavelet_path = '/path/to/SGDS_FWI/overthrust/wavelet5Hz.bin'
wavelet_np = np.fromfile(wavelet_path, dtype=np.float32)[:nt]
print(f"Wavelet: {wavelet_np.shape}, range [{wavelet_np.min():.4f}, {wavelet_np.max():.4f}]", flush=True)

wavelet = torch.from_numpy(wavelet_np).to(device)
wavelet = wavelet.view(nt, 1, 1)
source_amplitudes = wavelet.repeat(1, n_shots, n_sources_per_shot).to(device)
# deepwave expects (n_shots, n_sources_per_shot, nt)
source_amplitudes = source_amplitudes.permute(1, 2, 0).contiguous()

# ============================================================
# Source / receiver geometry
# ============================================================
source_locations = torch.zeros(n_shots, n_sources_per_shot, 2, dtype=torch.long, device=device)
source_locations[..., 1] = source_depth
source_locations[:, 0, 0] = torch.arange(n_shots) * d_source + first_source

receiver_locations = torch.zeros(n_shots, n_receivers_per_shot, 2, dtype=torch.long, device=device)
receiver_locations[..., 1] = receiver_depth
receiver_locations[:, :, 0] = (
    torch.arange(n_receivers_per_shot) * d_receiver + first_receiver
).repeat(n_shots, 1)

# ============================================================
# Generate observed data (forward modeling)
# ============================================================
obs_data_path = '/path/to/SGDS_FWI/overthrust/overthrust_observed_data.bin'
import os
if not os.path.exists(obs_data_path):
    print("Generating observed data (forward modeling)...", flush=True)
    v_true_dev = v_true.to(device)
    all_data = []
    batch_size_fwd = 4
    for b in range(0, n_shots, batch_size_fwd):
        e = min(b + batch_size_fwd, n_shots)
        out = scalar(
            v_true_dev, dx, dt,
            source_amplitudes=source_amplitudes[b:e],
            source_locations=source_locations[b:e],
            receiver_locations=receiver_locations[b:e],
            max_vel=vel_max, pml_width=pml_width, time_pad_frac=0.2,
        )
        all_data.append(out[-1].detach().cpu())
        print(f"  Forward: shots {b+1}-{e}/{n_shots}", flush=True)
    observed_data = torch.cat(all_data, dim=0)
    observed_data.numpy().tofile(obs_data_path)
    print(f"Saved observed data: {observed_data.shape} -> {obs_data_path}", flush=True)
    del v_true_dev; torch.cuda.empty_cache()
else:
    print(f"Loading observed data from {obs_data_path}", flush=True)

observed_data = (
    torch.from_file(obs_data_path, size=n_shots * n_receivers_per_shot * nt)
    .reshape(n_shots, n_receivers_per_shot, nt)
)
print(f"Observed data: {observed_data.shape}", flush=True)

# ============================================================
# FWI helpers
# ============================================================
def taper(x):
    return deepwave.common.cosine_taper_end(x, 100)

def total_variation(tensor):
    diff_y = torch.abs(tensor[1:, :] - tensor[:-1, :])
    diff_x = torch.abs(tensor[:, 1:] - tensor[:, :-1])
    return (torch.sum(diff_x) + torch.sum(diff_y)) / tensor.numel()

class Model(torch.nn.Module):
    def __init__(self, initial, min_vel, max_vel):
        super().__init__()
        self.min_vel = min_vel
        self.max_vel = max_vel
        self.model = torch.nn.Parameter(
            torch.logit((initial - min_vel) / (max_vel - min_vel))
        )
        ny_local = initial.shape[1]
        weight = torch.linspace(1.0, 5.0, ny_local).view(1, ny_local).to(initial.device)
        self.model.register_hook(lambda grad: grad * weight)

    def forward(self):
        return torch.sigmoid(self.model) * (self.max_vel - self.min_vel) + self.min_vel

# Build smooth initial model (water layer fixed)
v_true_np = v_true.cpu().numpy()
v_subsurface = v_true_np[:, n_water:]
ny_sub = ny - n_water
v_min_sub = 2365.0
v_max_sub = 6000.0
grad_1d = np.linspace(v_min_sub, v_max_sub, ny_sub)
v_subsurface_smooth = np.tile(grad_1d, (nx, 1))  # 1D linear gradient
v_init_np = v_true_np.copy()
v_init_np[:, n_water:] = v_subsurface_smooth
v_init = torch.from_numpy(v_init_np).float()
print(f"Smooth init: range [{v_init.min():.0f}, {v_init.max():.0f}] m/s", flush=True)
torch.save(v_init, '/path/to/SGDS_FWI/overthrust/v_init_smooth.pt')

observed_data_dev = taper(observed_data.to(device))

# ============================================================
# Mini-batch FWI
# ============================================================
batch_size = 4
n_epochs = 8
cutoff_freqs = [3, 5, 10, 15]

def run_fwi_baseline(tag, tv_weight=0.0):
    print(f"\n{'='*60}", flush=True)
    print(f"FWI Baseline: {tag} (tv_weight={tv_weight})", flush=True)
    print(f"{'='*60}", flush=True)

    model = Model(v_init.to(device), vel_min, vel_max).to(device)

    for cutoff_freq in cutoff_freqs:
        sos = butter(5, cutoff_freq, fs=1/dt, output='sos')
        sos_t = [torch.tensor(s).to(observed_data_dev.dtype).to(device) for s in sos]
        def filt(x):
            return biquad(biquad(biquad(x, *sos_t[0]), *sos_t[1]), *sos_t[2])
        od_filt = filt(observed_data_dev)
        optimiser = torch.optim.LBFGS(model.parameters(), line_search_fn='strong_wolfe')

        for epoch in range(n_epochs):
            def closure():
                optimiser.zero_grad()
                total_loss = 0.0
                for b in range(0, n_shots, batch_size):
                    e = min(b + batch_size, n_shots)
                    v = model()
                    out = scalar(
                        v, dx, dt,
                        source_amplitudes=source_amplitudes[b:e],
                        source_locations=source_locations[b:e],
                        receiver_locations=receiver_locations[b:e],
                        max_vel=vel_max, pml_width=pml_width, time_pad_frac=0.2,
                    )
                    out_filt = filt(taper(out[-1]))
                    bl = 1e2 * torch.nn.MSELoss()(out_filt, od_filt[b:e]) * (e - b) / n_shots
                    bl.backward()
                    total_loss += bl.item()
                if tv_weight > 0:
                    v_cur = model()
                    tv = tv_weight * total_variation(v_cur)
                    tv.backward()
                    total_loss += tv.item()
                return torch.tensor(total_loss, device=device, requires_grad=True)
            optimiser.step(closure)
            print(f"  [{tag}] Epoch {epoch+1}/{n_epochs}, {cutoff_freq}Hz, L={closure().item():.4e}", flush=True)

    v = model().detach().cpu()
    save_path = f'/path/to/SGDS_FWI/overthrust/inverted_velocity_overthrust_{tag}.pt'
    torch.save(v, save_path)
    print(f"Saved: {save_path}", flush=True)

    # Plot
    vmin, vmax_p = v_true.min().item(), v_true.max().item()
    _, ax = plt.subplots(3, figsize=(12, 9), sharex=True, sharey=True)
    ax[0].imshow(v_init.cpu().numpy().T, aspect='auto', cmap='seismic', vmin=vmin, vmax=vmax_p)
    ax[0].set_title("Smooth Initial")
    ax[1].imshow(v.numpy().T, aspect='auto', cmap='seismic', vmin=vmin, vmax=vmax_p)
    ax[1].set_title(f"FWI {tag}")
    ax[2].imshow(v_true.numpy().T, aspect='auto', cmap='seismic', vmin=vmin, vmax=vmax_p)
    ax[2].set_title("True")
    plt.tight_layout()
    plt.savefig(f'/path/to/SGDS_FWI/overthrust/fwi_{tag}.jpg', dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved plot: fwi_{tag}.jpg", flush=True)

    del model; torch.cuda.empty_cache()
    return v

# Run both baselines
v_fwi_l2 = run_fwi_baseline("fwi_l2", tv_weight=0.0)
v_fwi_tv = run_fwi_baseline("fwi_tv", tv_weight=1e-4)

print("\nFWI baselines DONE!", flush=True)
