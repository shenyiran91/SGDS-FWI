"""
Overthrust SGDS seed ablation.

Runs Ap3/downsample-multi SGDS from the FWI L2 seed and compares it
against the existing Ap3 SGDS result initialized from the FWI+TV seed.
"""
import os, subprocess, shutil, sys, json, numpy as np, torch
import torch.nn.functional as F
from torch.nn import Fold, Unfold
from torchaudio.functional import biquad
from scipy.ndimage import gaussian_filter
from scipy.signal import butter
import deepwave
from deepwave import scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================
# Parameters (matching fwi.py)
# ============================================================
ny_full, nx_full = 187, 801
n_water = 13
dx = 15.0

n_shots = 40
n_sources_per_shot = 1
d_source = 20          # covers 0-780 of 801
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
diff_vel_min = 2365.0  # Overthrust actual min velocity (remapped from diffusion [-1,1])
diff_vel_max = 6000.0  # Overthrust actual max velocity (remapped from diffusion [-1,1])

# SGDS schedule
sgds_t_start = 250
schedule = [250, 200, 150, 100, 50]
noise_scale = 0.3
fwi_epochs = 5
fwi_freqs = [3, 5, 10, 15]
tv_weight = 1e-4
batch_size = 4

out_base = '/path/to/SGDS_FWI/overthrust/sgds_seed_ablation'
os.makedirs(out_base, exist_ok=True)
with_tv_seed_ap3_path = '/path/to/SGDS_FWI/overthrust/sgds_results/ap3_downsample_multi/step4_tweedie_result.pt'

# ============================================================
# Load data
# ============================================================
data_path = '/path/to/SGDS_FWI/overthrust/overthrust2D'
model_true = np.fromfile(data_path, dtype=np.float32)
v_true = torch.from_numpy(model_true.reshape(nx_full, ny_full)).contiguous().float()

v_fwi_tv_path = '/path/to/SGDS_FWI/overthrust/inverted_velocity_overthrust_fwi_tv.pt'
v_fwi_l2_path = '/path/to/SGDS_FWI/overthrust/inverted_velocity_overthrust_fwi_l2.pt'
v_init_path = '/path/to/SGDS_FWI/overthrust/v_init_smooth.pt'

assert os.path.exists(v_fwi_tv_path), f"Run fwi.py first! Missing {v_fwi_tv_path}"
assert os.path.exists(v_fwi_l2_path), f"Run fwi.py first! Missing {v_fwi_l2_path}"

v_fwi_tv = torch.load(v_fwi_tv_path, map_location='cpu')
v_fwi_l2 = torch.load(v_fwi_l2_path, map_location='cpu')
v_init = torch.load(v_init_path, map_location='cpu')

# Load wavelet
wavelet_np = np.fromfile('/path/to/SGDS_FWI/overthrust/wavelet5Hz.bin', dtype=np.float32)[:nt]
wavelet = torch.from_numpy(wavelet_np).to(device).view(nt, 1, 1)
source_amplitudes = wavelet.repeat(1, n_shots, n_sources_per_shot).permute(1, 2, 0).contiguous().to(device)

# Observed data
obs_data_path = '/path/to/SGDS_FWI/overthrust/overthrust_observed_data.bin'
assert os.path.exists(obs_data_path), "Run fwi.py first to generate observed data!"
observed_data = (
    torch.from_file(obs_data_path, size=n_shots * n_receivers_per_shot * nt)
    .reshape(n_shots, n_receivers_per_shot, nt)
)

# Geometry
source_locations = torch.zeros(n_shots, n_sources_per_shot, 2, dtype=torch.long, device=device)
source_locations[..., 1] = source_depth
source_locations[:, 0, 0] = torch.arange(n_shots) * d_source + first_source

receiver_locations = torch.zeros(n_shots, n_receivers_per_shot, 2, dtype=torch.long, device=device)
receiver_locations[..., 1] = receiver_depth
receiver_locations[:, :, 0] = (
    torch.arange(n_receivers_per_shot) * d_receiver + first_receiver
).repeat(n_shots, 1)

print(f"True: {v_true.shape}, range [{v_true.min():.0f}, {v_true.max():.0f}]", flush=True)
print(f"FWI+TV: {v_fwi_tv.shape}, range [{v_fwi_tv.min():.0f}, {v_fwi_tv.max():.0f}]", flush=True)

# ============================================================
# FWI
# ============================================================
def taper(x): return deepwave.common.cosine_taper_end(x, 100)

def total_variation(tensor):
    return (torch.abs(tensor[:, 1:] - tensor[:, :-1]).sum() +
            torch.abs(tensor[1:, :] - tensor[:-1, :]).sum()) / tensor.numel()

class Model(torch.nn.Module):
    def __init__(self, initial, mn, mx):
        super().__init__()
        self.mn, self.mx = mn, mx
        self.model = torch.nn.Parameter(torch.logit((initial - mn) / (mx - mn)))
        ny_local = initial.shape[1]
        weight = torch.linspace(1.0, 5.0, ny_local).view(1, ny_local).to(initial.device)
        self.model.register_hook(lambda grad: grad * weight)
        
    def forward(self):
        return torch.sigmoid(self.model) * (self.mx - self.mn) + self.mn

def run_fwi(v_input, save_path, epochs=5, prefix="FWI"):
    """Multi-frequency FWI with mini-batching."""
    print(f"  [{prefix}] FWI ({epochs} ep × {len(fwi_freqs)} freqs)...", flush=True)
    torch.cuda.empty_cache()
    od = taper(observed_data.clone().to(device))
    model = Model(v_input.contiguous().to(device), vel_min, vel_max).to(device)
    loss_fn = torch.nn.MSELoss()

    for cutoff in fwi_freqs:
        sos = butter(5, cutoff, fs=1/dt, output='sos')
        st = [torch.tensor(s).to(od.dtype).to(device) for s in sos]
        def filt(x): return biquad(biquad(biquad(x, *st[0]), *st[1]), *st[2])
        od_f = filt(od)
        opt = torch.optim.LBFGS(model.parameters(), line_search_fn='strong_wolfe')
        for ep in range(epochs):
            def closure():
                opt.zero_grad(); lv = 0.0
                for b in range(0, n_shots, batch_size):
                    e = min(b + batch_size, n_shots); v = model()
                    out = scalar(v, dx, dt, source_amplitudes=source_amplitudes[b:e],
                                 source_locations=source_locations[b:e],
                                 receiver_locations=receiver_locations[b:e],
                                 max_vel=vel_max, pml_width=pml_width, time_pad_frac=0.2)
                    bl = 1e2 * loss_fn(filt(taper(out[-1])), od_f[b:e]) * (e-b)/n_shots
                    bl.backward(); lv += bl.item()
                tv = tv_weight * total_variation(model()); tv.backward(); lv += tv.item()
                return torch.tensor(lv, device=device, requires_grad=True)
            opt.step(closure)
            print(f"    [{prefix}] Ep {ep+1}/{epochs}, {cutoff}Hz, L={closure().item():.4e}", flush=True)

    v_out = model().detach().cpu()
    torch.save(v_out, save_path)
    del model, od; torch.cuda.empty_cache()
    return v_out

# ============================================================
# Patchification: Approach 1 - Direct patch at full res
# ============================================================
def patchify_ap1(v_input, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    patch_size, stride = 100, 80
    v_img = v_input.T.unsqueeze(0).unsqueeze(0).float()  # (1,1,ny,nx)
    h, w = v_img.shape[-2], v_img.shape[-1]
    pad_b = int(np.ceil(max(0, h - patch_size) / stride) * stride + patch_size - h)
    pad_r = int(np.ceil(max(0, w - patch_size) / stride) * stride + patch_size - w)
    if h == patch_size: pad_b = 0
    if w == patch_size: pad_r = 0
    vp = F.pad(v_img, (0, pad_r, 0, pad_b), mode="reflect")
    patches = Unfold(kernel_size=patch_size, stride=stride)(vp)
    meta = {"h": h, "w": w, "pad_b": pad_b, "pad_r": pad_r, "ps": patch_size, "st": stride,
            "ph": vp.shape[-2], "pw": vp.shape[-1]}
    torch.save(meta, os.path.join(save_dir, "meta.pt"))
    n = patches.shape[-1]
    for i in range(n):
        p = patches[0, :, i].reshape(patch_size, patch_size)
        p = torch.clamp(p, diff_vel_min, diff_vel_max)
        torch.save(p, os.path.join(save_dir, f"patch_{i:04d}.pt"))
    return n

def fold_ap1(patch_dir):
    meta = torch.load(os.path.join(patch_dir, "meta.pt"))
    files = sorted([os.path.join(patch_dir, f) for f in os.listdir(patch_dir)
                    if f.startswith("patch_") and f.endswith(".pt")])
    pts = [torch.load(f, map_location='cpu').view(1, -1) for f in files]
    pt = torch.cat(pts, dim=0).T.unsqueeze(0)
    fold = Fold(output_size=(meta["ph"], meta["pw"]), kernel_size=meta["ps"], stride=meta["st"])
    v = fold(pt) / fold(torch.ones_like(pt))
    return v[0, 0, :meta["h"], :meta["w"]].T.contiguous()

# ============================================================
# Patchification: Approach 2 - Downsample to single 100x100
# ============================================================
def patchify_ap2(v_input, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    v_img = v_input.T.unsqueeze(0).unsqueeze(0).float()
    h, w = v_img.shape[-2], v_img.shape[-1]
    p = F.interpolate(v_img, size=(100, 100), mode='bilinear', align_corners=False).squeeze()
    p = torch.clamp(p, diff_vel_min, diff_vel_max)
    meta = {"h": h, "w": w}
    torch.save(meta, os.path.join(save_dir, "meta.pt"))
    torch.save(p, os.path.join(save_dir, "patch_0000.pt"))
    return 1

def fold_ap2(patch_dir):
    meta = torch.load(os.path.join(patch_dir, "meta.pt"))
    p = torch.load(os.path.join(patch_dir, "patch_0000.pt"), map_location='cpu')
    if p.ndim > 2: p = p.squeeze()
    v = F.interpolate(p.unsqueeze(0).unsqueeze(0), size=(meta["h"], meta["w"]),
                      mode='bilinear', align_corners=False).squeeze()
    return v.T.contiguous()

# ============================================================
# Patchification: Approach 3 - 2x downsample then multi-patch
# ============================================================
def patchify_ap3(v_input, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    patch_size, stride = 100, 80
    v_img = v_input.T.unsqueeze(0).unsqueeze(0).float()
    h_orig, w_orig = v_img.shape[-2], v_img.shape[-1]
    h_ds, w_ds = h_orig // 2, w_orig // 2
    v_ds = F.interpolate(v_img, size=(h_ds, w_ds), mode='bilinear', align_corners=False)
    h, w = v_ds.shape[-2], v_ds.shape[-1]
    pad_b = int(np.ceil(max(0, h - patch_size) / stride) * stride + patch_size - h)
    pad_r = int(np.ceil(max(0, w - patch_size) / stride) * stride + patch_size - w)
    if h <= patch_size: pad_b = max(0, patch_size - h)
    if w <= patch_size: pad_r = max(0, patch_size - w)
    vp = F.pad(v_ds, (0, pad_r, 0, pad_b), mode="reflect")
    patches = Unfold(kernel_size=patch_size, stride=stride)(vp)
    meta = {"h_orig": h_orig, "w_orig": w_orig, "h": h, "w": w,
            "pad_b": pad_b, "pad_r": pad_r, "ps": patch_size, "st": stride,
            "ph": vp.shape[-2], "pw": vp.shape[-1]}
    torch.save(meta, os.path.join(save_dir, "meta.pt"))
    n = patches.shape[-1]
    for i in range(n):
        p = patches[0, :, i].reshape(patch_size, patch_size)
        p = torch.clamp(p, diff_vel_min, diff_vel_max)
        torch.save(p, os.path.join(save_dir, f"patch_{i:04d}.pt"))
    return n

def fold_ap3(patch_dir):
    meta = torch.load(os.path.join(patch_dir, "meta.pt"))
    files = sorted([os.path.join(patch_dir, f) for f in os.listdir(patch_dir)
                    if f.startswith("patch_") and f.endswith(".pt")])
    pts = [torch.load(f, map_location='cpu').view(1, -1) for f in files]
    pt = torch.cat(pts, dim=0).T.unsqueeze(0)
    fold = Fold(output_size=(meta["ph"], meta["pw"]), kernel_size=meta["ps"], stride=meta["st"])
    v_ds = fold(pt) / fold(torch.ones_like(pt))
    v_ds = v_ds[0:1, 0:1, :meta["h"], :meta["w"]]
    v_up = F.interpolate(v_ds, size=(meta["h_orig"], meta["w_orig"]),
                         mode='bilinear', align_corners=False)
    return v_up.squeeze().T.contiguous()

# ============================================================
# Patchification: Approach 4 - Column-wise slicing
# ============================================================
def patchify_ap4(v_input, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    col_width, col_stride = 100, 80
    v_img = v_input.T  # (ny, nx)
    h, w = v_img.shape
    strips, starts = [], []
    x = 0
    while x + col_width <= w:
        strips.append(v_img[:, x:x+col_width])
        starts.append(x); x += col_stride
    if x < w:
        strips.append(v_img[:, w-col_width:w])
        starts.append(w - col_width)
    meta = {"h": h, "w": w, "col_width": col_width, "starts": starts}
    torch.save(meta, os.path.join(save_dir, "meta.pt"))
    for i, s in enumerate(strips):
        p = F.interpolate(s.unsqueeze(0).unsqueeze(0).float(), size=(100, 100),
                          mode='bilinear', align_corners=False).squeeze()
        p = torch.clamp(p, diff_vel_min, diff_vel_max)
        torch.save(p, os.path.join(save_dir, f"patch_{i:04d}.pt"))
    return len(strips)

def fold_ap4(patch_dir):
    meta = torch.load(os.path.join(patch_dir, "meta.pt"))
    h, w, cw = meta["h"], meta["w"], meta["col_width"]
    starts = meta["starts"]
    files = sorted([os.path.join(patch_dir, f) for f in os.listdir(patch_dir)
                    if f.startswith("patch_") and f.endswith(".pt")])
    result = torch.zeros(h, w)
    weight = torch.zeros(h, w)
    for i, f in enumerate(files):
        p = torch.load(f, map_location='cpu')
        if p.ndim > 2: p = p.squeeze()
        p_up = F.interpolate(p.unsqueeze(0).unsqueeze(0), size=(h, cw),
                             mode='bilinear', align_corners=False).squeeze()
        xs = starts[i]
        result[:, xs:xs+cw] += p_up
        weight[:, xs:xs+cw] += 1.0
    return (result / weight.clamp(min=1)).T.contiguous()

# ============================================================
# Diffusion helpers
# ============================================================
def run_diffusion(in_dir, out_dir, t, mode='tweedie'):
    os.makedirs(out_dir, exist_ok=True)
    meta_src = os.path.join(in_dir, "meta.pt")
    if os.path.exists(meta_src):
        shutil.copy(meta_src, os.path.join(out_dir, "meta.pt"))
    files = sorted([f for f in os.listdir(in_dir) if f.startswith("patch_") and f.endswith(".pt")])
    fwimode = '3' if mode == 'sdedit' else '2'
    print(f"  {mode}(t={t}) on {len(files)} patches [FWIMODE={fwimode}]...", flush=True)
    for i, f in enumerate(files):
        op = os.path.join(out_dir, f)
        if os.path.exists(op): continue
        torch.cuda.empty_cache()
        env = os.environ.copy()
        env.update({
            'FWIMODE': fwimode,
            'TRUE_NUM': '0',
            'DIFFUSION_OUT_PATH': op,
            'SDE_INPUT_PATCH': os.path.join(in_dir, f),
            'SDE_TIME_THRESHOLD': str(t),
            'DIFF_VEL_MIN': str(diff_vel_min),
            'DIFF_VEL_MAX': str(diff_vel_max),
        })
        subprocess.run(["python", "auto_eval.py"], env=env, cwd="/path/to/SGDS_FWI",
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if (i+1) % 10 == 0 or (i+1) == len(files):
            print(f"    {i+1}/{len(files)} done", flush=True)

def add_noise_patches(in_dir, out_dir, t):
    os.makedirs(out_dir, exist_ok=True)
    meta_src = os.path.join(in_dir, "meta.pt")
    if os.path.exists(meta_src):
        shutil.copy(meta_src, os.path.join(out_dir, "meta.pt"))
    files = sorted([f for f in os.listdir(in_dir) if f.startswith("patch_") and f.endswith(".pt")])
    eta = noise_scale * (t / schedule[0])
    for f in files:
        p = torch.load(os.path.join(in_dir, f), map_location='cpu')
        if p.ndim > 2: p = p.squeeze()
        p = torch.clamp(p, diff_vel_min, diff_vel_max)
        p_norm = 2.0 * (p - diff_vel_min) / (diff_vel_max - diff_vel_min) - 1.0
        p_noisy = p_norm + torch.randn_like(p_norm) * eta
        p_vel = torch.clamp((p_noisy + 1.0) / 2.0 * (diff_vel_max - diff_vel_min) + diff_vel_min,
                            diff_vel_min, diff_vel_max)
        torch.save(p_vel, os.path.join(out_dir, f))
    print(f"  Added noise (η={eta:.3f}) to {len(files)} patches", flush=True)

# ============================================================
# Metrics
# ============================================================
def compute_psnr(pred, true):
    mse = torch.mean((pred - true) ** 2).item()
    if mse == 0: return float('inf')
    data_range = true.max().item() - true.min().item()
    return 10 * np.log10(data_range ** 2 / mse)

def compute_ssim(pred, true, window_size=11):
    """Simple SSIM for 2D tensors."""
    C1, C2 = (0.01 * (true.max() - true.min())).item()**2, (0.03 * (true.max() - true.min())).item()**2
    mu1 = F.avg_pool2d(pred.unsqueeze(0).unsqueeze(0), window_size, stride=1, padding=window_size//2)
    mu2 = F.avg_pool2d(true.unsqueeze(0).unsqueeze(0), window_size, stride=1, padding=window_size//2)
    mu1_sq, mu2_sq, mu12 = mu1**2, mu2**2, mu1*mu2
    s1_sq = F.avg_pool2d(pred.unsqueeze(0).unsqueeze(0)**2, window_size, stride=1, padding=window_size//2) - mu1_sq
    s2_sq = F.avg_pool2d(true.unsqueeze(0).unsqueeze(0)**2, window_size, stride=1, padding=window_size//2) - mu2_sq
    s12 = F.avg_pool2d((pred*true).unsqueeze(0).unsqueeze(0), window_size, stride=1, padding=window_size//2) - mu12
    ssim_map = ((2*mu12 + C1)*(2*s12 + C2)) / ((mu1_sq + mu2_sq + C1)*(s1_sq + s2_sq + C2))
    return ssim_map.mean().item()

# ============================================================
# SGDS Runner
# ============================================================
def run_sgds(approach_name, patchify_fn, fold_fn, seed_model, seed_label):
    d = os.path.join(out_base, approach_name)
    os.makedirs(d, exist_ok=True)
    intermediates = []

    # --- Step 0: SDEdit init ---
    init_path = os.path.join(d, 'sgds_init.pt')
    print(f"\n{'='*60}", flush=True)
    print(f"[{approach_name}] Step 0: SDEdit init from {seed_label} (t={sgds_t_start})", flush=True)
    print(f"{'='*60}", flush=True)

    if not os.path.exists(init_path):
        pd = os.path.join(d, 'step0_patches')
        n = patchify_fn(seed_model, pd)
        print(f"  {n} patches created", flush=True)
        sd = os.path.join(d, 'step0_sdedit')
        run_diffusion(pd, sd, sgds_t_start, mode='sdedit')
        v_sdedit = fold_fn(sd)
        torch.save(v_sdedit, init_path)
    else:
        v_sdedit = torch.load(init_path, map_location='cpu')
    intermediates.append((v_sdedit.clone(), f'SDEdit(t={sgds_t_start})'))

    prev_model = v_sdedit

    # --- SGDS Steps ---
    for step_i, threshold in enumerate(schedule[1:], start=1):
        print(f"\n{'='*60}", flush=True)
        print(f"[{approach_name}] Step {step_i}: t={threshold}", flush=True)
        print(f"{'='*60}", flush=True)

        fwi_path = os.path.join(d, f'step{step_i}_fwi.pt')
        if not os.path.exists(fwi_path):
            v_in = torch.clamp(prev_model, vel_min+1, vel_max-1).contiguous()
            v_fwi_out = run_fwi(v_in, fwi_path, epochs=fwi_epochs,
                                prefix=f"SGDS-FWI-{step_i}")
        else:
            v_fwi_out = torch.load(fwi_path, map_location='cpu')
            print(f"  Loaded FWI step {step_i}", flush=True)
        intermediates.append((v_fwi_out.clone(), f'FWI-{step_i}'))

        pd = os.path.join(d, f'step{step_i}_patches')
        if not os.path.exists(pd):
            n = patchify_fn(v_fwi_out, pd)
            print(f"  {n} patches", flush=True)

        nd = os.path.join(d, f'step{step_i}_noisy')
        if not os.path.exists(nd):
            add_noise_patches(pd, nd, threshold)

        td = os.path.join(d, f'step{step_i}_tweedie')
        tweedie_done_path = os.path.join(d, f'step{step_i}_tweedie_result.pt')
        if not os.path.exists(tweedie_done_path):
            run_diffusion(nd, td, threshold, mode='tweedie')
            v_tw = fold_fn(td)
            torch.save(v_tw, tweedie_done_path)
        else:
            v_tw = torch.load(tweedie_done_path, map_location='cpu')
        intermediates.append((v_tw.clone(), f'Tweedie(t={threshold})'))

        prev_model = v_tw

    # --- Plot all ---
    print(f"\n[{approach_name}] Plotting...", flush=True)
    vmin, vmax_plot = v_true.min().item(), v_true.max().item()

    all_imgs = [(v_init, 'Smooth Init')] + \
               [(v_fwi_l2, 'FWI L2'), (v_fwi_tv, 'FWI+TV')] + \
               intermediates + \
               [(v_true, 'True')]

    n = len(all_imgs)
    fig, axes = plt.subplots(n, 1, figsize=(14, n * 1.8), sharex=True, sharey=True)
    for ax, (img, title) in zip(axes, all_imgs):
        im = ax.imshow(img.detach().numpy().T, aspect='auto', cmap='seismic',
                       vmin=vmin, vmax=vmax_plot)
        psnr = compute_psnr(img.float(), v_true.float())
        ax.set_title(f'{approach_name}: {title} (PSNR={psnr:.1f}dB)', fontsize=10, fontweight='bold')
        ax.set_ylabel('Depth')
    axes[-1].set_xlabel('Horizontal')
    fig.colorbar(im, ax=axes.tolist(), shrink=0.4, label='Velocity (m/s)')
    plt.tight_layout()
    plot_path = os.path.join(d, f'sgds_{approach_name}.jpg')
    plt.savefig(plot_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {plot_path}", flush=True)
    return prev_model


# ============================================================
# Final FWI after SGDS
# ============================================================
def run_final_fwi(v_sgds, approach_name):
    d = os.path.join(out_base, approach_name)
    final_path = os.path.join(d, 'sgds_final_fwi.pt')
    if not os.path.exists(final_path):
        v_in = torch.clamp(v_sgds, vel_min+1, vel_max-1).contiguous()
        v_out = run_fwi(v_in, final_path, epochs=8, prefix=f"FINAL-FWI-{approach_name}")
    else:
        v_out = torch.load(final_path, map_location='cpu')
        print(f"  Loaded final FWI for {approach_name}", flush=True)
    return v_out


# ============================================================
# RUN
# ============================================================
print(f"SGDS Schedule: {schedule}", flush=True)
print(f"Noise scale: {noise_scale}, FWI epochs: {fwi_epochs}", flush=True)
print(f"FWI freqs: {fwi_freqs}", flush=True)

approach_name = "ap3_from_fwi_l2_seed"

print(f"\n{'#'*70}", flush=True)
print(f"# {approach_name.upper()}")
print(f"{'#'*70}", flush=True)
v_sgds_l2_seed = run_sgds(approach_name, patchify_ap3, fold_ap3, v_fwi_l2, "FWI L2 seed")

# ============================================================
# Final comparison for the seed ablation
# ============================================================
print("\n" + "="*70, flush=True)
print("OVERTHRUST SGDS SEED ABLATION", flush=True)
print("="*70, flush=True)

assert os.path.exists(with_tv_seed_ap3_path), f"Missing TV-seed result: {with_tv_seed_ap3_path}"
v_sgds_tv_seed = torch.load(with_tv_seed_ap3_path, map_location='cpu')

def compute_rmse(pred, true):
    return torch.sqrt(torch.mean((pred - true) ** 2)).item()

def compute_rel_l2(pred, true):
    return (torch.linalg.norm((pred - true).reshape(-1)) /
            torch.linalg.norm(true.reshape(-1))).item()

def metric_dict(pred):
    rmse = compute_rmse(pred.float(), v_true.float())
    data_range = (v_true.max() - v_true.min()).item()
    return {
        "psnr": float(compute_psnr(pred.float(), v_true.float())),
        "ssim": float(compute_ssim(pred.float(), v_true.float())),
        "rmse_m_per_s": float(rmse),
        "nrmse": float(rmse / data_range),
        "rel_l2": float(compute_rel_l2(pred.float(), v_true.float())),
    }

items = [
    (v_init, 'Smooth linear init'),
    (v_fwi_l2, 'FWI L2 seed'),
    (v_fwi_tv, 'FWI+TV seed'),
    (v_sgds_l2_seed, 'SGDS from FWI L2 seed'),
    (v_sgds_tv_seed, 'SGDS from FWI+TV seed'),
    (v_true, 'True'),
]

metrics = {
    "case": "Overthrust",
    "initial_model": "linear smooth initial model",
    "comparison": "SGDS Ap3/downsample-multi initialized from FWI L2 seed vs FWI+TV seed",
    "schedule": schedule,
    "fwi_epochs_per_sgds_step": fwi_epochs,
    "metrics": {},
}

print("\n--- Metrics ---", flush=True)
for img, label in items[:-1]:
    m = metric_dict(img)
    metrics["metrics"][label] = m
    print(
        f"  {label:32s} PSNR={m['psnr']:6.2f} dB  SSIM={m['ssim']:.4f}  "
        f"RMSE={m['rmse_m_per_s']:.2f}  NRMSE={m['nrmse']:.4f}  RelL2={m['rel_l2']:.4f}",
        flush=True,
    )

metrics_path = os.path.join(out_base, "overthrust_sgds_seed_ablation_metrics.json")
with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=2)
print(f"\nSaved metrics: {metrics_path}", flush=True)

vmin, vmax_p = v_true.min().item(), v_true.max().item()
n = len(items)
fig, axes = plt.subplots(n, 1, figsize=(16, n * 1.8), sharex=True, sharey=True)
for ax, (img, label) in zip(axes, items):
    psnr = compute_psnr(img.float(), v_true.float())
    im = ax.imshow(img.detach().numpy().T, aspect='auto', cmap='seismic', vmin=vmin, vmax=vmax_p)
    ax.set_title(f'{label} (PSNR={psnr:.1f}dB)', fontsize=10, fontweight='bold')
    ax.set_ylabel('Depth')
axes[-1].set_xlabel('Horizontal')
fig.colorbar(im, ax=axes.tolist(), shrink=0.3, label='Velocity (m/s)')
plt.tight_layout()
outpath = os.path.join(out_base, 'overthrust_sgds_seed_ablation.jpg')
plt.savefig(outpath, dpi=200, bbox_inches='tight')
plt.close()
print(f"Saved plot: {outpath}", flush=True)
print("ALL DONE!", flush=True)
