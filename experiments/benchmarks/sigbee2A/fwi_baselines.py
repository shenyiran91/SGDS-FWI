"""
Sigbee2A FWI Baselines: L2 and L2+TV
Based on user's notebook code. Saves to /path/to/SGDS_FWI/sigbee2A/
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
import os

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
out_dir = '/path/to/SGDS_FWI/sigbee2A'
os.makedirs(out_dir, exist_ok=True)

# ============================================================
# Model & Data
# ============================================================
ny, nx, dx = 301, 801, 30.48

vdata = np.fromfile('/path/to/SGDS_FWI/sigsbee2A_resample.bin', dtype=np.float32)
vdata = vdata.reshape((ny, nx), order='F') * 1000
v_true = torch.from_numpy(vdata.T).contiguous().to(torch.float32)

v_init = torch.tensor(1/gaussian_filter(1/v_true.numpy(), 40)).to(device)

n_shots, n_sources_per_shot, d_source, first_source, source_depth = 40, 1, 20, 1, 1
n_receivers_per_shot, d_receiver, first_receiver, receiver_depth = 200, 4, 1, 0
freq, nt, dt = 5, 500, 0.03
peak_time = 1.5 / freq
pml_width = [10, 10, 0, 10]
batch_size = 10  # mini-batch for memory safety

observed_data = (
    torch.from_file('/path/to/SGDS_FWI/small_sigsbee_data.bin',
                    size=n_shots*n_receivers_per_shot*nt)
    .reshape(n_shots, n_receivers_per_shot, nt)
).to(device)

# Setup
source_locations = torch.zeros(n_shots, n_sources_per_shot, 2, dtype=torch.long, device=device)
source_locations[..., 1] = source_depth
source_locations[:, 0, 0] = torch.arange(n_shots) * d_source + first_source

receiver_locations = torch.zeros(n_shots, n_receivers_per_shot, 2, dtype=torch.long, device=device)
receiver_locations[..., 1] = receiver_depth
receiver_locations[:, :, 0] = (torch.arange(n_receivers_per_shot) * d_receiver + first_receiver).repeat(n_shots, 1)

source_amplitudes = deepwave.wavelets.ricker(freq, nt, dt, peak_time).repeat(n_shots, n_sources_per_shot, 1).to(device)
loss_fn = torch.nn.MSELoss()

def taper(x): return deepwave.common.cosine_taper_end(x, 100)
observed_data = taper(observed_data)

def total_variation(tensor):
    diff_y = torch.abs(tensor[1:, :] - tensor[:-1, :])
    diff_x = torch.abs(tensor[:, 1:] - tensor[:, :-1])
    return (diff_x.sum() + diff_y.sum()) / tensor.numel()

class Model(torch.nn.Module):
    def __init__(self, initial, min_vel, max_vel):
        super().__init__()
        self.min_vel, self.max_vel = min_vel, max_vel
        self.model = torch.nn.Parameter(torch.logit((initial - min_vel) / (max_vel - min_vel)))
    def forward(self):
        return torch.sigmoid(self.model) * (self.max_vel - self.min_vel) + self.min_vel

def run_fwi(label, tv_weight=0.0, freqs=[3, 5, 10, 15], n_epochs=10):
    save_path = os.path.join(out_dir, f'fwi_{label}.pt')
    plot_path = os.path.join(out_dir, f'fwi_{label}.jpg')
    if os.path.exists(save_path):
        print(f"[{label}] Already exists, loading...", flush=True)
        return torch.load(save_path, map_location='cpu')

    print(f"\n{'='*60}", flush=True)
    print(f"[{label}] FWI ({n_epochs} ep × {len(freqs)} freqs, TV={tv_weight})", flush=True)
    print(f"{'='*60}", flush=True)

    torch.cuda.empty_cache()
    model = Model(v_init, 1400, 5000).to(device)

    for cutoff_freq in freqs:
        sos = butter(5, cutoff_freq, fs=1/dt, output='sos')
        sos_t = [torch.tensor(s).to(observed_data.dtype).to(device) for s in sos]
        def filt(x): return biquad(biquad(biquad(x, *sos_t[0]), *sos_t[1]), *sos_t[2])
        od_filt = filt(observed_data)
        optimiser = torch.optim.LBFGS(model.parameters(), line_search_fn='strong_wolfe')

        for epoch in range(n_epochs):
            def closure():
                optimiser.zero_grad()
                total_loss = 0.0
                for b in range(0, n_shots, batch_size):
                    e = min(b + batch_size, n_shots)
                    v = model()
                    out = scalar(v, dx, dt,
                                 source_amplitudes=source_amplitudes[b:e],
                                 source_locations=source_locations[b:e],
                                 receiver_locations=receiver_locations[b:e],
                                 max_vel=5000, pml_width=pml_width, time_pad_frac=0.2)
                    out_filt = filt(taper(out[-1]))
                    bl = 1e2 * loss_fn(out_filt, od_filt[b:e]) * (e-b)/n_shots
                    bl.backward()
                    total_loss += bl.item()
                if tv_weight > 0:
                    tv = tv_weight * total_variation(model())
                    tv.backward()
                    total_loss += tv.item()
                return torch.tensor(total_loss, device=device, requires_grad=True)
            optimiser.step(closure)
            print(f"  [{label}] Ep {epoch+1}/{n_epochs}, {cutoff_freq}Hz, L={closure().item():.4e}", flush=True)

    v_out = model().detach().cpu()
    torch.save(v_out, save_path)

    vmin, vmax = v_true.min(), v_true.max()
    fig, ax = plt.subplots(3, figsize=(10.5, 10.5), sharex=True, sharey=True)
    ax[0].imshow(v_init.cpu().T, aspect='auto', cmap='seismic', vmin=vmin, vmax=vmax)
    ax[0].set_title("Initial (smooth σ=40)")
    ax[1].imshow(v_out.T, aspect='auto', cmap='seismic', vmin=vmin, vmax=vmax)
    ax[1].set_title(f"FWI {label}")
    ax[2].imshow(v_true.T, aspect='auto', cmap='seismic', vmin=vmin, vmax=vmax)
    ax[2].set_title("True")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {plot_path}", flush=True)

    del model; torch.cuda.empty_cache()
    return v_out

# ============================================================
# Run both
# ============================================================
v_fwi_l2 = run_fwi("l2", tv_weight=0.0)
v_fwi_tv = run_fwi("tv", tv_weight=1e-2)

print("\nBaselines done!", flush=True)
print(f"FWI L2 range: [{v_fwi_l2.min():.0f}, {v_fwi_l2.max():.0f}]", flush=True)
print(f"FWI+TV range: [{v_fwi_tv.min():.0f}, {v_fwi_tv.max():.0f}]", flush=True)
