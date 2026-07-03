import os, torch, numpy as np
import torch.nn.functional as F
from torch.nn import Fold
from scipy.ndimage import gaussian_filter, label, binary_dilation
from scipy.interpolate import griddata
from scipy.signal import butter
from torchaudio.functional import biquad
import deepwave; from deepwave import scalar
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr_fn, structural_similarity as ssim_fn

device = torch.device('cuda')
base_dir = '/path/to/SGDS_FWI/sigbee2A'
out_dir = os.path.join(base_dir, 'summary_figs')
os.makedirs(out_dir, exist_ok=True)

ny, nx, dx = 301, 801, 30.48
n_shots, batch_size = 40, 4 # increased batch_size to 4 to speed up
nt, dt = 500, 0.03
pml_width = [10, 10, 0, 10]
vel_min, vel_max = 1400.0, 5000.0
tv_weight = 1e-2

vdata = np.fromfile('/path/to/SGDS_FWI/sigsbee2A_resample.bin', dtype=np.float32)
v_true = torch.from_numpy((vdata.reshape((ny, nx), order='F') * 1000).T).contiguous().float()
vt = v_true.numpy(); dr = vt.max() - vt.min()

def nrmse(p, t): return np.sqrt(np.mean((p-t)**2)) / np.sqrt(np.mean(t**2))

# -------------------------------------------------------------
# 1. Load basic models
# -------------------------------------------------------------
# Initial model
v_init = 1 / gaussian_filter(1/vt, sigma=40)

v_l2 = torch.load(os.path.join(base_dir, 'fwi_l2.pt'), map_location='cpu').numpy()
v_l2_tv = torch.load(os.path.join(base_dir, 'fwi_tv.pt'), map_location='cpu').numpy()
# W2+TV seed
v_w2_tv = torch.load(os.path.join(base_dir, 'w2_adam_exp', 'fwi_w2_tv_adam.pt'), map_location='cpu').numpy()

# -------------------------------------------------------------
# 2. Re-compute Final Salt Readsorption (AP3 t=200 -> Flood 7Hz)
# -------------------------------------------------------------
td = os.path.join(base_dir, 'tweedie_sweep_exp', 'T_AP3_t200')
meta = torch.load(os.path.join(td, 'meta.pt'), weights_only=False)
p = torch.load(os.path.join(td, 'patch_0000.pt'), map_location='cpu', weights_only=False)
if p.ndim > 2: p = p.squeeze()
v_t200 = F.interpolate(p.unsqueeze(0).unsqueeze(0), size=(meta['ho'], meta['wo']), mode='bilinear', align_corners=False).squeeze().T.contiguous().numpy()

v_s5 = gaussian_filter(v_t200, sigma=5)
raw_mask = (v_s5 > 4000.0)
labeled, n_comp = label(raw_mask)
if n_comp > 0:
    sizes = [np.sum(labeled == i) for i in range(1, n_comp + 1)]
    clean_mask = (labeled == (np.argmax(sizes) + 1))
else:
    clean_mask = raw_mask
dilated_mask = binary_dilation(clean_mask, structure=np.ones((5,5), dtype=bool), iterations=2)
v_masked = v_s5.copy()
v_masked[dilated_mask] = 4500.0

yy, xx = np.mgrid[0:nx, 0:ny]
bg_mask = ~dilated_mask
bg_pts = np.column_stack([yy[bg_mask], xx[bg_mask]])
bg_vals = v_masked[bg_mask]
salt_pts = np.column_stack([yy[dilated_mask], xx[dilated_mask]])
v_flood = v_masked.copy()
v_flood[dilated_mask] = griddata(bg_pts, bg_vals, salt_pts, method='linear', fill_value=2500.0)
v_flood[dilated_mask] = gaussian_filter(v_flood, sigma=3)[dilated_mask]

# Data for FWI
observed_data = torch.from_file('/path/to/SGDS_FWI/small_sigsbee_data.bin', size=n_shots*200*nt).reshape(n_shots, 200, nt).to(device)
od = deepwave.common.cosine_taper_end(observed_data, 100)
sl = torch.zeros(n_shots, 1, 2, dtype=torch.long, device=device)
sl[..., 1] = 1; sl[:, 0, 0] = torch.arange(n_shots) * 20 + 1
rl = torch.zeros(n_shots, 200, 2, dtype=torch.long, device=device)
rl[:, :, 0] = (torch.arange(200) * 4 + 1).repeat(n_shots, 1)
l2_loss = torch.nn.MSELoss()

sa_dict = {}
for freq in [5, 7]: sa_dict[freq] = deepwave.wavelets.ricker(freq, nt, dt, 1.5/freq).repeat(n_shots, 1, 1).to(device)
def get_od_f(freq):
    sos = butter(5, freq, fs=1/dt, output='sos')
    st_f = [torch.tensor(s).to(od.dtype).to(device) for s in sos]
    return filt(od, st_f), lambda x: filt(x, st_f)
def filt(x, st_f): return biquad(biquad(biquad(x, *st_f[0]), *st_f[1]), *st_f[2])

class StandardFWIModel(torch.nn.Module):
    def __init__(self, v_in):
        super().__init__()
        self.m = torch.nn.Parameter(torch.logit((v_in - vel_min) / (vel_max - vel_min)))
    def forward(self): return torch.sigmoid(self.m) * (vel_max - vel_min) + vel_min

model_flood = StandardFWIModel(torch.from_numpy(v_flood).float().to(device)).to(device)
opt_flood = torch.optim.Adam(model_flood.parameters(), lr=0.02)

print("Computing Flood 7Hz background (5Hz 10ep -> 7Hz 10ep)...")
for freq in [5, 7]:
    od_f, filt_fn = get_od_f(freq)
    for ep in range(10):
        opt_flood.zero_grad()
        for b in range(0, n_shots, batch_size):
            ee = min(b+batch_size, n_shots)
            out = scalar(model_flood(), dx, dt, source_amplitudes=sa_dict[freq][b:ee], source_locations=sl[b:ee],
                         receiver_locations=rl[b:ee], max_vel=5000, pml_width=pml_width, time_pad_frac=0.2)
            l = 1e2 * l2_loss(filt_fn(deepwave.common.cosine_taper_end(out[-1], 100)), od_f[b:ee]) * (ee-b)/n_shots
            l.backward()
        v_cur = model_flood()
        tv = tv_weight * (torch.abs(v_cur[:,1:]-v_cur[:,:-1]).sum() + torch.abs(v_cur[1:,:]-v_cur[:-1,:]).sum()) / v_cur.numel()
        tv.backward()
        torch.nn.utils.clip_grad_norm_(model_flood.parameters(), max_norm=1.0)
        opt_flood.step()
    print(f"Finished {freq}Hz block.")

v_bg = model_flood().detach().cpu().numpy()
v_final_sgds = v_bg.copy()
v_final_sgds[dilated_mask] = 4500.0 # Salt Readsorption

torch.save(torch.from_numpy(v_final_sgds), os.path.join(out_dir, 'v_final_sgds.pt'))

# -------------------------------------------------------------
# 3. Plotting
# -------------------------------------------------------------
images = [
    (v_init, "Initial Model"),
    (v_l2, "FWI L2 Baseline"),
    (v_l2_tv, "FWI L2+TV Baseline"),
    (v_w2_tv, "FWI W2+TV (SGDS Seed)"),
    (v_final_sgds, "Final SGDS Pipeline"),
    (vt, "Ground Truth (Sigsbee2A)")
]

fig, axes = plt.subplots(3, 2, figsize=(20, 10), sharex=True, sharey=True)
axes = axes.flatten()
vmin, vmax = vt.min(), vt.max()

for ax, (v, title) in zip(axes, images):
    im = ax.imshow(v.T, aspect='auto', cmap='seismic', vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=12, fontweight='bold', pad=8)
    ax.set_ylabel('Depth', fontsize=10)

for i in [4, 5]:
    axes[i].set_xlabel('Horizontal', fontsize=10)

# Single common colorbar
cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7]) 
fig.colorbar(im, cax=cbar_ax, label='Velocity (m/s)')

plt.subplots_adjust(right=0.9, hspace=0.35, wspace=0.1)
save_path = os.path.join(out_dir, 'sigbee2a_model.jpg')
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"Saved figure to {save_path}")
