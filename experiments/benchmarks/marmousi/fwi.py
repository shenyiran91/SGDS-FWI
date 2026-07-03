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

device = torch.device('cuda' if torch.cuda.is_available()
                      else 'cpu')
ny = 321
nx = 921
dx = 4.0

# Read the binary file as float64 (double)
vdata = np.fromfile('/path/to/SGDS_FWI/vel.rsf@', dtype=np.float32)

#print("Total elements:", vdata.size)
vdata = vdata.reshape((ny, nx), order='F')
vdata *= 1000  # convert to m/s

v_true = torch.from_numpy(vdata.T).contiguous().to(torch.float32)

n_shots = 20
n_sources_per_shot = 1
d_source = 46        # shot every 14 m
first_source = 1    # start at 10 m
source_depth = 20    # just below 20 m water layer

n_receivers_per_shot = 184
d_receiver = 5      # 1 m receiver spacing
first_receiver = 1  # 80 m from left
receiver_depth = 20  # same as source

freq = 50
nt = 350
dt = 0.004
peak_time = 1.5 / freq

observed_data = (
    torch.from_file('/path/to/SGDS_FWI/small_marmousi_data.bin',
                    size=n_shots*n_receivers_per_shot*nt)
    .reshape(n_shots, n_receivers_per_shot, nt)
)

# source_locations
source_locations = torch.zeros(n_shots, n_sources_per_shot, 2,
                               dtype=torch.long, device=device)
source_locations[..., 1] = source_depth
source_locations[:, 0, 0] = (torch.arange(n_shots) * d_source +
                             first_source)

# receiver_locations
receiver_locations = torch.zeros(n_shots, n_receivers_per_shot, 2,
                                 dtype=torch.long, device=device)
receiver_locations[..., 1] = receiver_depth
receiver_locations[:, :, 0] = (
    (torch.arange(n_receivers_per_shot) * d_receiver +
     first_receiver)
    .repeat(n_shots, 1)
)

# source_amplitudes
source_amplitudes = (
    (deepwave.wavelets.ricker(freq, nt, dt, peak_time))
    .repeat(n_shots, n_sources_per_shot, 1).to(device)
)
loss_fn = torch.nn.MSELoss()

# Regularization functions
def total_variation(tensor):
    """
    Compute the total variation of a 2D tensor.
    """
    diff_y = torch.abs(tensor[1:, :] - tensor[:-1, :])  # Vertical differences
    diff_x = torch.abs(tensor[:, 1:] - tensor[:, :-1])  # Horizontal differences
    tv = torch.sum(diff_x) + torch.sum(diff_y)
    return tv

# Define a function to taper the ends of traces
def taper(x):
    return deepwave.common.cosine_taper_end(x, 100)

# Generate a velocity model constrained to be within a desired range
class Model(torch.nn.Module):
    def __init__(self, initial, min_vel, max_vel):
        super().__init__()
        self.min_vel = min_vel
        self.max_vel = max_vel
        self.model = torch.nn.Parameter(
            torch.logit((initial - min_vel) /
                        (max_vel - min_vel))
        )

    def forward(self):
        return (torch.sigmoid(self.model) *
                (self.max_vel - self.min_vel) +
                self.min_vel)

observed_data = taper(observed_data.to(device))

# Mini-batch size to avoid OOM
batch_size = 4

# ============================================================
# PART 1: FWI (L2 only)
# ============================================================
print("="*60)
print("PART 1: FWI (L2 only)")
print("="*60, flush=True)

v_init = (torch.tensor(1/gaussian_filter(1/v_true.numpy(), 80))
          .to(device))
model = Model(v_init, 1500, 5500).to(device)

n_epochs = 8

for cutoff_freq in [10, 15, 20, 25, 30, 35]:
    sos = butter(5, cutoff_freq, fs=1/dt, output='sos')
    sos = [torch.tensor(sosi).to(observed_data.dtype).to(device)
           for sosi in sos]

    def filt(x):
        return biquad(biquad(biquad(x, *sos[0]), *sos[1]), *sos[2])
    observed_data_filt = filt(observed_data)
    optimiser = torch.optim.LBFGS(model.parameters(),
                                  line_search_fn='strong_wolfe')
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
                    max_vel=5500,
                    pml_freq=freq,
                    time_pad_frac=0.2,
                )
                out_filt = filt(taper(out[-1]))
                batch_loss = 1e6 * loss_fn(out_filt, observed_data_filt[b:e]) * (e - b) / n_shots
                batch_loss.backward()
                total_loss += batch_loss.item()
            return torch.tensor(total_loss, device=device, requires_grad=True)

        optimiser.step(closure)
        print(f"Epoch {epoch+1}/{n_epochs}, "
              f"Loss: {closure().item():.4f}, "
              f"Cutoff: {cutoff_freq} Hz", flush=True)

v = model()
torch.save(v.detach().cpu(), "inverted_velocity_multi_marmousi_fwi_init80_l2.pt")
print("Saved FWI L2 result", flush=True)

vmin = v_true.min()
vmax = v_true.max()
_, ax = plt.subplots(3, figsize=(10.5, 10.5), sharex=True, sharey=True)
ax[0].imshow(v_init.cpu().T, aspect='auto', cmap='seismic', vmin=vmin, vmax=vmax)
ax[0].set_title("Initial")
ax[1].imshow(v.detach().cpu().T, aspect='auto', cmap='seismic', vmin=vmin, vmax=vmax)
ax[1].set_title("Out")
ax[2].imshow(v_true.cpu().T, aspect='auto', cmap='seismic', vmin=vmin, vmax=vmax)
ax[2].set_title("True")
plt.tight_layout()
plt.savefig('example_increasing_freq_fwi_init80_l2.jpg', dpi=200)
plt.close()
print("Saved FWI L2 plot", flush=True)

# ============================================================
# PART 2: FWI + TV
# ============================================================
print("="*60)
print("PART 2: FWI + TV")
print("="*60, flush=True)

v_init = (torch.tensor(1/gaussian_filter(1/v_true.numpy(), 80))
          .to(device))
model = Model(v_init, 1500, 5500).to(device)

n_epochs = 8
tv_weight = 1e-8

for cutoff_freq in [10, 15, 20, 25, 30, 35]:
    sos = butter(5, cutoff_freq, fs=1/dt, output='sos')
    sos = [torch.tensor(sosi).to(observed_data.dtype).to(device)
           for sosi in sos]

    def filt(x):
        return biquad(biquad(biquad(x, *sos[0]), *sos[1]), *sos[2])
    observed_data_filt = filt(observed_data)
    optimiser = torch.optim.LBFGS(model.parameters(),
                                  line_search_fn='strong_wolfe')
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
                    max_vel=5500,
                    pml_freq=freq,
                    time_pad_frac=0.2,
                )
                out_filt = filt(taper(out[-1]))
                l2_loss = 1e6 * loss_fn(out_filt, observed_data_filt[b:e]) * (e - b) / n_shots
                l2_loss.backward()
                total_loss += l2_loss.item()
            # TV regularization (on full model, once per closure)
            v_cur = model()
            tv_loss = tv_weight * total_variation(v_cur)
            tv_loss.backward()
            total_loss += tv_loss.item()
            return torch.tensor(total_loss, device=device, requires_grad=True)

        optimiser.step(closure)
        loss_val = closure().item()
        print(f"Epoch {epoch+1}/{n_epochs}, "
              f"Loss: {loss_val:.4e}, "
              f"Cutoff: {cutoff_freq} Hz", flush=True)

v = model()
torch.save(v.detach().cpu(), "inverted_velocity_multi_marmousi_fwi_init80_tv.pt")
print("Saved FWI+TV result", flush=True)

vmin = v_true.min()
vmax = v_true.max()
_, ax = plt.subplots(3, figsize=(10.5, 10.5), sharex=True, sharey=True)
ax[0].imshow(v_init.cpu().T, aspect='auto', cmap='seismic', vmin=vmin, vmax=vmax)
ax[0].set_title("Initial")
ax[1].imshow(v.detach().cpu().T, aspect='auto', cmap='seismic', vmin=vmin, vmax=vmax)
ax[1].set_title("Out")
ax[2].imshow(v_true.cpu().T, aspect='auto', cmap='seismic', vmin=vmin, vmax=vmax)
ax[2].set_title("True")
plt.tight_layout()
plt.savefig('example_increasing_freq_fwi_init80_tv.jpg', dpi=200)
plt.close()
print("Saved FWI+TV plot", flush=True)
print("Done!")