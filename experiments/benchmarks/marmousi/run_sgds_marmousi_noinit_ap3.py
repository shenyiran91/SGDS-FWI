"""
Full SGDS Pipeline for Marmousi.

Algorithm (from run_case.py):
  1. SDEdit(t=σ₁) on FWI+TV → init model
  2. For each t in schedule[1:]:
     a. FWI (L2, 5 epochs, multi-freq) on prev output
     b. Patchify FWI output
     c. Add exploration noise (η = 0.3 × t/t_start)
     d. Tweedie(t) on noisy patches → reconstruct
  3. Final output = last Tweedie output

Runs two patchification approaches:
  - Ap1: Direct patch (full-res, stride=90, ~44 patches)
  - Ap4: Column-wise slicing (~12 strips)

Saves all intermediates and produces comparison plots.
"""
import os, subprocess, shutil, sys, json, math, numpy as np, torch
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
# Parameters
# ============================================================
ny_full, nx_full, dx = 321, 921, 4.0
n_shots, n_sources_per_shot, d_source, first_source, source_depth = 20, 1, 46, 1, 20
n_receivers_per_shot, d_receiver, first_receiver, receiver_depth = 184, 5, 1, 20
freq, nt, dt = 50, 350, 0.004
peak_time = 1.5 / freq
vel_min, vel_max = 1500.0, 5500.0
diff_vel_min, diff_vel_max = 1500.0, 4500.0  # diffusion training range

# SGDS schedule
sgds_t_start = 250
schedule = [250, 200, 150, 100, 50]
noise_scale = 0.3
fwi_epochs = 5
fwi_freqs = [10, 15, 20, 25, 30, 35]
tv_weight = 1e-8
batch_size = 4  # mini-batch for FWI

out_base = '/path/to/SGDS_FWI/marmousi/sgds_noinit_ablation'
with_init_ap3_path = '/path/to/SGDS_FWI/marmousi/sgds_results/ap3_downsample_multi/step4_tweedie_result.pt'

# ============================================================
# Load data
# ============================================================
vdata = np.fromfile('/path/to/SGDS_FWI/vel.rsf@', dtype=np.float32)
vdata = vdata.reshape((ny_full, nx_full), order='F') * 1000
v_true = torch.from_numpy(vdata.T).contiguous().float()  # (921, 321)

v_fwi_tv = torch.load('/path/to/SGDS_FWI/marmousi/inverted_velocity_multi_marmousi_fwi_init80_tv.pt',
                       map_location='cpu')
v_fwi_l2 = torch.load('/path/to/SGDS_FWI/marmousi/inverted_velocity_multi_marmousi_fwi_init80_l2.pt',
                       map_location='cpu')
v_init = torch.tensor(1.0 / gaussian_filter(1.0 / v_true.numpy(), 80)).float()

observed_data = (
    torch.from_file('/path/to/SGDS_FWI/small_marmousi_data.bin',
                    size=n_shots * n_receivers_per_shot * nt)
    .reshape(n_shots, n_receivers_per_shot, nt)
)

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
    def forward(self):
        return torch.sigmoid(self.model) * (self.mx - self.mn) + self.mn

def run_fwi(v_input, save_path, epochs=5, prefix="FWI"):
    """Multi-frequency FWI with mini-batching."""
    print(f"  [{prefix}] FWI ({epochs} ep × {len(fwi_freqs)} freqs)...", flush=True)
    torch.cuda.empty_cache()
    sa = deepwave.wavelets.ricker(freq, nt, dt, peak_time).repeat(n_shots, 1, 1).to(device)
    sl = torch.zeros(n_shots, 1, 2, dtype=torch.long, device=device)
    sl[..., 1] = source_depth; sl[:, 0, 0] = torch.arange(n_shots) * d_source + first_source
    rl = torch.zeros(n_shots, n_receivers_per_shot, 2, dtype=torch.long, device=device)
    rl[..., 1] = receiver_depth
    rl[:, :, 0] = (torch.arange(n_receivers_per_shot) * d_receiver + first_receiver).repeat(n_shots, 1)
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
                    out = scalar(v, dx, dt, source_amplitudes=sa[b:e], source_locations=sl[b:e],
                                 receiver_locations=rl[b:e], max_vel=5500, pml_freq=freq, time_pad_frac=0.2)
                    bl = 1e6 * loss_fn(filt(taper(out[-1])), od_f[b:e]) * (e-b)/n_shots
                    bl.backward(); lv += bl.item()
                tv = tv_weight * total_variation(model()); tv.backward(); lv += tv.item()
                return torch.tensor(lv, device=device, requires_grad=True)
            opt.step(closure)
            print(f"    [{prefix}] Ep {ep+1}/{epochs}, {cutoff}Hz, L={closure().item():.4e}", flush=True)

    v_out = model().detach().cpu()
    torch.save(v_out, save_path)
    del model, sa, sl, rl, od; torch.cuda.empty_cache()
    return v_out

# ============================================================
# Patchification modes
# ============================================================
def patchify_ap1(v_input, save_dir):
    """Approach 1: Direct patch at full resolution."""
    os.makedirs(save_dir, exist_ok=True)
    patch_size, stride = 100, 90
    v_img = v_input.T.unsqueeze(0).unsqueeze(0).float()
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
    return v[0, 0, :meta["h"], :meta["w"]].T.contiguous()  # back to (921, 321)

# ============================================================
# Patchification: Approach 2 - Downsample Single Patch
# ============================================================
def patchify_ap2(v_input, save_dir):
    """Approach 2: Downsample entire domain to ONE single 100x100 patch."""
    os.makedirs(save_dir, exist_ok=True)
    v_img = v_input.T
    p = F.interpolate(v_img.unsqueeze(0).unsqueeze(0).float(), size=(100, 100), mode='bilinear', align_corners=False).squeeze()
    p = torch.clamp(p, diff_vel_min, diff_vel_max)
    torch.save(p, os.path.join(save_dir, "patch_0000.pt"))
    return 1

def fold_ap2(patch_dir):
    p = torch.load(os.path.join(patch_dir, "patch_0000.pt"), map_location='cpu')
    p_up = F.interpolate(p.unsqueeze(0).unsqueeze(0), size=(321, 921), mode='bilinear', align_corners=False).squeeze()
    return p_up.T.contiguous()

# ============================================================
# Patchification: Approach 3 - 2x downsample then multi-patch
# ============================================================
def patchify_ap3(v_input, save_dir):
    """Approach 3: 2x downsample then multi-patch."""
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

def patchify_ap4(v_input, save_dir):
    """Approach 4: Column-wise slicing."""
    os.makedirs(save_dir, exist_ok=True)
    col_width, col_stride = 100, 80
    v_img = v_input.T  # (321, 921)
    h, w = v_img.shape
    strips, starts = [], []
    x = 0
    while x + col_width <= w:
        strips.append(v_img[:, x:x+col_width])
        starts.append(x)
        x += col_stride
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
    return (result / weight.clamp(min=1)).T.contiguous()  # (921, 321)

# ============================================================
# Diffusion helpers
# ============================================================
def run_diffusion(in_dir, out_dir, t, mode='tweedie'):
    """Run diffusion on all patches. mode='sdedit' (FWIMODE=3) or 'tweedie' (FWIMODE=2)."""
    os.makedirs(out_dir, exist_ok=True)
    # Copy meta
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
        })
        subprocess.run(["python", "auto_eval.py"], env=env, cwd="/path/to/SGDS_FWI",
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if (i+1) % 10 == 0 or (i+1) == len(files):
            print(f"    {i+1}/{len(files)} done", flush=True)

def add_noise_patches(in_dir, out_dir, t):
    """Add exploration noise to patches."""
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
# SGDS Runner
# ============================================================
def run_sgds(approach_name, patchify_fn, fold_fn):
    """Run full SGDS pipeline for one patchification approach."""
    d = os.path.join(out_base, approach_name)
    os.makedirs(d, exist_ok=True)
    intermediates = []  # (label, tensor) for plotting

    # --- Step 0: no SDEdit init ablation ---
    print(f"\n{'='*60}", flush=True)
    print(f"[{approach_name}] Step 0: NO SDEdit init; start directly from FWI+TV", flush=True)
    print(f"{'='*60}", flush=True)

    prev_model = v_fwi_tv.clone()
    intermediates.append((prev_model.clone(), 'FWI+TV seed'))

    # --- SGDS Steps ---
    for step_i, threshold in enumerate(schedule[1:], start=1):
        print(f"\n{'='*60}", flush=True)
        print(f"[{approach_name}] Step {step_i}: t={threshold}", flush=True)
        print(f"{'='*60}", flush=True)

        # Step a: FWI
        fwi_path = os.path.join(d, f'step{step_i}_fwi.pt')
        if not os.path.exists(fwi_path):
            v_in = torch.clamp(prev_model, vel_min+1, vel_max-1).contiguous()
            v_fwi_out = run_fwi(v_in, fwi_path, epochs=fwi_epochs,
                                prefix=f"SGDS-FWI-{step_i}")
        else:
            v_fwi_out = torch.load(fwi_path, map_location='cpu')
            print(f"  Loaded FWI step {step_i}", flush=True)
        intermediates.append((v_fwi_out.clone(), f'FWI-{step_i}'))

        # Step b: Patchify
        pd = os.path.join(d, f'step{step_i}_patches')
        if not os.path.exists(pd):
            n = patchify_fn(v_fwi_out, pd)
            print(f"  {n} patches", flush=True)

        # Step c: Add noise
        nd = os.path.join(d, f'step{step_i}_noisy')
        if not os.path.exists(nd):
            add_noise_patches(pd, nd, threshold)

        # Step d: Tweedie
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
        ax.set_title(f'{approach_name}: {title}', fontsize=10, fontweight='bold')
        ax.set_ylabel('Depth')
    axes[-1].set_xlabel('Horizontal')
    fig.colorbar(im, ax=axes.tolist(), shrink=0.4, label='Velocity (m/s)')
    plt.tight_layout()
    plot_path = os.path.join(d, f'sgds_{approach_name}.jpg')
    plt.savefig(plot_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {plot_path}", flush=True)
    return prev_model


def orient_to_ref(pred, ref):
    pred = pred.detach().cpu().numpy() if hasattr(pred, 'detach') else np.asarray(pred)
    ref = ref.detach().cpu().numpy() if hasattr(ref, 'detach') else np.asarray(ref)
    candidates = []
    if pred.shape == ref.shape:
        candidates.append(pred)
    if pred.T.shape == ref.shape:
        candidates.append(pred.T)
    if not candidates:
        raise ValueError(f"No matching orientation: pred={pred.shape}, ref={ref.shape}")
    return min(candidates, key=lambda x: float(np.mean((x - ref) ** 2)))


def compute_metrics(pred, ref):
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    ref_np = ref.detach().cpu().numpy() if hasattr(ref, 'detach') else np.asarray(ref)
    pred_np = orient_to_ref(pred, ref_np)
    diff = pred_np - ref_np
    rmse = math.sqrt(float(np.mean(diff ** 2)))
    ref_range = float(ref_np.max() - ref_np.min())
    ref_norm = math.sqrt(float(np.mean(ref_np ** 2)))
    return {
        'PSNR': float(peak_signal_noise_ratio(ref_np, pred_np, data_range=ref_range)),
        'SSIM': float(structural_similarity(ref_np, pred_np, data_range=ref_range)),
        'RMSE': rmse,
        'NRMSE': float(rmse / ref_range),
        'RelL2': float(rmse / ref_norm),
    }


# ============================================================
# RUN
# ============================================================
print(f"SGDS Schedule: {schedule}", flush=True)
print(f"Noise scale: {noise_scale}, FWI epochs: {fwi_epochs}", flush=True)
print(f"FWI freqs: {fwi_freqs}", flush=True)

# Run Approach 1 (Direct Patch)
print("\n" + "#"*70, flush=True)
print("# ABLATION: APPROACH 3 without SDEdit initialization")
print("#"*70, flush=True)
v_sgds_ap3 = run_sgds("ap3_downsample_multi_no_sdedit_init", patchify_ap3, fold_ap3)

# Final comparison
print("\nFinal comparison plot...", flush=True)
vmin, vmax = v_true.min().item(), v_true.max().item()
items = [
    (v_init, 'Smooth Init (σ=80)'),
    (v_fwi_tv, 'FWI+TV Baseline'),
    (v_sgds_ap3, 'SGDS Ap3 without SDEdit init'),
    (v_true, 'True'),
]
fig, axes = plt.subplots(len(items), 1, figsize=(14, len(items) * 2), sharex=True, sharey=True)
for ax, (img, title) in zip(axes, items):
    im = ax.imshow(img.detach().numpy().T, aspect='auto', cmap='seismic', vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_ylabel('Depth')
axes[-1].set_xlabel('Horizontal')
fig.colorbar(im, ax=axes.tolist(), shrink=0.5, label='Velocity (m/s)')
plt.tight_layout()
plt.savefig(os.path.join(out_base, 'final_comparison_no_sdedit_init.jpg'), dpi=200, bbox_inches='tight')
plt.close()
print(f"Saved: {out_base}/final_comparison_no_sdedit_init.jpg")

metrics = {
    'FWI_TV_seed': compute_metrics(v_fwi_tv, v_true),
    'SGDS_without_SDEdit_init_Ap3': compute_metrics(v_sgds_ap3, v_true),
}
if os.path.exists(with_init_ap3_path):
    metrics['SGDS_with_SDEdit_init_Ap3'] = compute_metrics(torch.load(with_init_ap3_path, map_location='cpu'), v_true)
summary = {
    'model': 'Marmousi',
    'experiment': 'SGDS Ap3 initialization ablation',
    'schedule': schedule,
    'noise_scale': noise_scale,
    'fwi_epochs': fwi_epochs,
    'metrics': metrics,
    'without_init_path': os.path.join(out_base, 'ap3_downsample_multi_no_sdedit_init', 'step4_tweedie_result.pt'),
    'with_init_path': with_init_ap3_path,
}
with open(os.path.join(out_base, 'marmousi_sgds_init_ablation_metrics.json'), 'w') as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2), flush=True)
print("ALL DONE!")
