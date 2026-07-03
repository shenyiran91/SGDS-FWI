"""
SGDS Pipeline for Sigbee2A — using v3 fine-tuned model (20% salt oversampled).

Algorithm: SDEdit(t=250) init → [FWI → noise → Tweedie]×4 → Final FWI
Schedule: [250, 200, 150, 100, 50]

Run selected approaches (default: Ap2) with model-350 checkpoint.
"""
import os, subprocess, shutil, numpy as np, torch
import torch.nn.functional as F
from torch.nn import Fold, Unfold
from torchaudio.functional import biquad
from scipy.ndimage import gaussian_filter
from scipy.signal import butter
from skimage.metrics import structural_similarity as ssim
import deepwave
from deepwave import scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================
# Sigbee2A Parameters
# ============================================================
ny, nx, dx = 301, 801, 30.48
n_shots, d_source, first_source, source_depth = 40, 20, 1, 1
n_receivers_per_shot, d_receiver, first_receiver, receiver_depth = 200, 4, 1, 0
freq, nt, dt = 5, 500, 0.03
peak_time = 1.5 / freq
pml_width = [10, 10, 0, 10]
vel_min, vel_max = 1400.0, 5000.0
diff_vel_min, diff_vel_max = 1500.0, 4500.0
batch_size = 4

# SGDS schedule
schedule = [250, 200, 150, 100, 50]
noise_scale = 0.3
fwi_epochs = 10
fwi_freqs = [3, 5, 10, 15]
tv_weight = 1e-2

base_dir = '/path/to/SGDS_FWI/sigbee2A'
checkpoint_num = int(os.environ.get('CHECKPOINT_NUM', 350))

# ============================================================
# Load data
# ============================================================
vdata = np.fromfile('/path/to/SGDS_FWI/sigsbee2A_resample.bin', dtype=np.float32)
vdata = vdata.reshape((ny, nx), order='F') * 1000
v_true = torch.from_numpy(vdata.T).contiguous().float()  # (801, 301)

v_fwi_l2 = torch.load(os.path.join(base_dir, 'fwi_l2.pt'), map_location='cpu')
v_fwi_tv = torch.load(os.path.join(base_dir, 'fwi_tv.pt'), map_location='cpu')
v_init = torch.tensor(1/gaussian_filter(1/v_true.numpy(), 40)).float()

observed_data = (
    torch.from_file('/path/to/SGDS_FWI/small_sigsbee_data.bin',
                    size=n_shots*n_receivers_per_shot*nt)
    .reshape(n_shots, n_receivers_per_shot, nt)
)

print(f"True: {v_true.shape}, [{v_true.min():.0f}, {v_true.max():.0f}]", flush=True)
print(f"FWI+TV: [{v_fwi_tv.min():.0f}, {v_fwi_tv.max():.0f}]", flush=True)
print(f"Schedule: {schedule}, noise={noise_scale}, ckpt={checkpoint_num}", flush=True)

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

def run_fwi(v_input, save_path, prefix="FWI"):
    if os.path.exists(save_path):
        print(f"  [{prefix}] Cached, loading...", flush=True)
        return torch.load(save_path, map_location='cpu')
    print(f"  [{prefix}] FWI ({fwi_epochs} ep × {len(fwi_freqs)} freqs)...", flush=True)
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
        for ep in range(fwi_epochs):
            def closure():
                opt.zero_grad(); lv = 0.0
                for b in range(0, n_shots, batch_size):
                    e = min(b + batch_size, n_shots); v = model()
                    out = scalar(v, dx, dt, source_amplitudes=sa[b:e], source_locations=sl[b:e],
                                 receiver_locations=rl[b:e], max_vel=5000, pml_width=pml_width, time_pad_frac=0.2)
                    bl = 1e2 * loss_fn(filt(taper(out[-1])), od_f[b:e]) * (e-b)/n_shots
                    bl.backward(); lv += bl.item()
                tv = tv_weight * total_variation(model()); tv.backward(); lv += tv.item()
                return torch.tensor(lv, device=device, requires_grad=True)
            opt.step(closure)
            print(f"    [{prefix}] Ep {ep+1}/{fwi_epochs}, {cutoff}Hz, L={closure().item():.4e}", flush=True)

    v_out = model().detach().cpu()
    torch.save(v_out, save_path)
    del model, sa, sl, rl, od; torch.cuda.empty_cache()
    return v_out

# ============================================================
# Patchification: 4 approaches
# ============================================================
def patchify_ap1(v_input, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    ps, st = 100, 90
    v_img = v_input.T.unsqueeze(0).unsqueeze(0).float()
    h, w = v_img.shape[-2], v_img.shape[-1]
    pad_b = int(np.ceil(max(0, h-ps)/st)*st + ps - h) if h != ps else 0
    pad_r = int(np.ceil(max(0, w-ps)/st)*st + ps - w) if w != ps else 0
    vp = F.pad(v_img, (0, pad_r, 0, pad_b), mode="reflect")
    meta = {"h": h, "w": w, "ph": vp.shape[-2], "pw": vp.shape[-1], "ps": ps, "st": st}
    torch.save(meta, os.path.join(save_dir, "meta.pt"))
    patches = Unfold(kernel_size=ps, stride=st)(vp)
    for i in range(patches.shape[-1]):
        p = torch.clamp(patches[0,:,i].reshape(ps,ps), diff_vel_min, diff_vel_max)
        torch.save(p, os.path.join(save_dir, f"patch_{i:04d}.pt"))
    return patches.shape[-1]

def fold_ap1(patch_dir):
    meta = torch.load(os.path.join(patch_dir, "meta.pt"))
    files = sorted([os.path.join(patch_dir,f) for f in os.listdir(patch_dir) if f.startswith("patch_") and f.endswith(".pt")])
    pts = [torch.load(f, map_location='cpu').view(1,-1) for f in files]
    pt = torch.cat(pts, dim=0).T.unsqueeze(0)
    fold = Fold(output_size=(meta["ph"], meta["pw"]), kernel_size=meta["ps"], stride=meta["st"])
    v = fold(pt) / fold(torch.ones_like(pt))
    return v[0,0,:meta["h"],:meta["w"]].T.contiguous()

def patchify_ap2(v_input, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    ps, st, tgt_h = 100, 50, 100
    v_img = v_input.T.unsqueeze(0).unsqueeze(0).float()
    ho, wo = v_img.shape[-2], v_img.shape[-1]
    tw = int(np.round(wo * (tgt_h / ho)))
    vd = F.interpolate(v_img, size=(tgt_h, tw), mode='bilinear', align_corners=False)
    h, w = vd.shape[-2], vd.shape[-1]
    pad_b = 0
    pad_r = int(np.ceil(max(0,w-ps)/st)*st + ps - w) if w > ps else ps - w
    vp = F.pad(vd, (0, pad_r, 0, pad_b), mode="reflect")
    meta = {"ho": ho, "wo": wo, "h": h, "w": w, "ph": vp.shape[-2], "pw": vp.shape[-1], "ps": ps, "st": st}
    torch.save(meta, os.path.join(save_dir, "meta.pt"))
    patches = Unfold(kernel_size=ps, stride=st)(vp)
    for i in range(patches.shape[-1]):
        p = torch.clamp(patches[0,:,i].reshape(ps,ps), diff_vel_min, diff_vel_max)
        torch.save(p, os.path.join(save_dir, f"patch_{i:04d}.pt"))
    return patches.shape[-1]

def fold_ap2(patch_dir):
    meta = torch.load(os.path.join(patch_dir, "meta.pt"))
    files = sorted([os.path.join(patch_dir,f) for f in os.listdir(patch_dir) if f.startswith("patch_") and f.endswith(".pt")])
    pts = [torch.load(f, map_location='cpu').view(1,-1) for f in files]
    pt = torch.cat(pts, dim=0).T.unsqueeze(0)
    fold = Fold(output_size=(meta["ph"], meta["pw"]), kernel_size=meta["ps"], stride=meta["st"])
    v = fold(pt) / fold(torch.ones_like(pt))
    vc = v[0,0,:meta["h"],:meta["w"]]
    vu = F.interpolate(vc.unsqueeze(0).unsqueeze(0), size=(meta["ho"], meta["wo"]),
                       mode='bilinear', align_corners=False).squeeze()
    return vu.T.contiguous()

def patchify_ap3(v_input, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    v_img = v_input.T.unsqueeze(0).unsqueeze(0).float()
    ho, wo = v_img.shape[-2], v_img.shape[-1]
    vd = F.interpolate(v_img, size=(100,100), mode='bilinear', align_corners=False)
    meta = {"ho": ho, "wo": wo}
    torch.save(meta, os.path.join(save_dir, "meta.pt"))
    p = torch.clamp(vd.squeeze(), diff_vel_min, diff_vel_max)
    torch.save(p, os.path.join(save_dir, "patch_0000.pt"))
    return 1

def fold_ap3(patch_dir):
    meta = torch.load(os.path.join(patch_dir, "meta.pt"))
    p = torch.load(os.path.join(patch_dir, "patch_0000.pt"), map_location='cpu')
    if p.ndim > 2: p = p.squeeze()
    vu = F.interpolate(p.unsqueeze(0).unsqueeze(0), size=(meta["ho"], meta["wo"]),
                       mode='bilinear', align_corners=False).squeeze()
    return vu.T.contiguous()

def patchify_ap4(v_input, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    cw, cs = 100, 80
    v_img = v_input.T
    h, w = v_img.shape
    strips, starts = [], []
    x = 0
    while x + cw <= w:
        strips.append(v_img[:, x:x+cw]); starts.append(x); x += cs
    if x < w:
        strips.append(v_img[:, w-cw:w]); starts.append(w-cw)
    meta = {"h": h, "w": w, "cw": cw, "starts": starts}
    torch.save(meta, os.path.join(save_dir, "meta.pt"))
    for i, s in enumerate(strips):
        p = F.interpolate(s.unsqueeze(0).unsqueeze(0).float(), size=(100,100),
                          mode='bilinear', align_corners=False).squeeze()
        p = torch.clamp(p, diff_vel_min, diff_vel_max)
        torch.save(p, os.path.join(save_dir, f"patch_{i:04d}.pt"))
    return len(strips)

def fold_ap4(patch_dir):
    meta = torch.load(os.path.join(patch_dir, "meta.pt"))
    h, w, cw, starts = meta["h"], meta["w"], meta["cw"], meta["starts"]
    files = sorted([os.path.join(patch_dir,f) for f in os.listdir(patch_dir) if f.startswith("patch_") and f.endswith(".pt")])
    result, weight = torch.zeros(h,w), torch.zeros(h,w)
    for i, f in enumerate(files):
        p = torch.load(f, map_location='cpu')
        if p.ndim > 2: p = p.squeeze()
        pu = F.interpolate(p.unsqueeze(0).unsqueeze(0), size=(h, cw),
                           mode='bilinear', align_corners=False).squeeze()
        result[:, starts[i]:starts[i]+cw] += pu
        weight[:, starts[i]:starts[i]+cw] += 1.0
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
        env.update({'FWIMODE': fwimode, 'TRUE_NUM': '0', 'DIFFUSION_OUT_PATH': op,
                    'SDE_INPUT_PATCH': os.path.join(in_dir, f), 'SDE_TIME_THRESHOLD': str(t),
                    'CHECKPOINT_NUM': str(checkpoint_num)})
        subprocess.run(["python", "auto_eval.py"], env=env, cwd="/path/to/SGDS_FWI",
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if (i+1) % 5 == 0 or (i+1) == len(files):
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
        pn = 2.0*(p - diff_vel_min)/(diff_vel_max - diff_vel_min) - 1.0
        pn = pn + torch.randn_like(pn) * eta
        pv = torch.clamp((pn+1.0)/2.0*(diff_vel_max-diff_vel_min) + diff_vel_min, diff_vel_min, diff_vel_max)
        torch.save(pv, os.path.join(out_dir, f))
    print(f"  Noise (η={eta:.3f}) on {len(files)} patches", flush=True)

# ============================================================
# SGDS Runner
# ============================================================
def run_sgds(ap_name, patchify_fn, fold_fn):
    d = os.path.join(base_dir, f'sgds_v3_{ap_name}')
    os.makedirs(d, exist_ok=True)
    intermediates = []  # (tensor, label)

    # Step 0: SDEdit init — try reuse from sdedit comparison
    init_path = os.path.join(d, 'sgds_init.pt')
    print(f"\n{'#'*60}", flush=True)
    print(f"[{ap_name}] Step 0: SDEdit init (t={schedule[0]})", flush=True)
    print(f"{'#'*60}", flush=True)

    cached_sdedit = None  # Don't reuse old model results
    if os.path.exists(init_path):
        v_sdedit = torch.load(init_path, map_location='cpu')
        print(f"  Loaded cached init", flush=True)
    elif cached_sdedit and os.path.exists(cached_sdedit):
        v_sdedit = torch.load(cached_sdedit, map_location='cpu')
        torch.save(v_sdedit, init_path)
        print(f"  Reused from sdedit comparison", flush=True)
    else:
        pd = os.path.join(d, 'step0_patches')
        n = patchify_fn(v_fwi_tv, pd)
        print(f"  {n} patches", flush=True)
        sd = os.path.join(d, 'step0_sdedit')
        run_diffusion(pd, sd, schedule[0], mode='sdedit')
        v_sdedit = fold_fn(sd)
        torch.save(v_sdedit, init_path)
    intermediates.append((v_sdedit.clone(), f'SDEdit(t={schedule[0]})'))

    prev = v_sdedit

    # SGDS Steps
    for si, threshold in enumerate(schedule[1:], start=1):
        print(f"\n[{ap_name}] Step {si}: t={threshold}", flush=True)

        # FWI
        fwi_path = os.path.join(d, f'step{si}_fwi.pt')
        v_fwi = run_fwi(torch.clamp(prev, vel_min+1, vel_max-1).contiguous(),
                        fwi_path, prefix=f"{ap_name}-FWI-{si}")
        intermediates.append((v_fwi.clone(), f'FWI-{si}'))

        # Patchify
        pd = os.path.join(d, f'step{si}_patches')
        if not os.path.exists(pd):
            n = patchify_fn(v_fwi, pd); print(f"  {n} patches", flush=True)

        # Noise
        nd = os.path.join(d, f'step{si}_noisy')
        if not os.path.exists(nd):
            add_noise_patches(pd, nd, threshold)

        # Tweedie
        td = os.path.join(d, f'step{si}_tweedie')
        tw_path = os.path.join(d, f'step{si}_tweedie_result.pt')
        if not os.path.exists(tw_path):
            run_diffusion(nd, td, threshold, mode='tweedie')
            v_tw = fold_fn(td)
            torch.save(v_tw, tw_path)
        else:
            v_tw = torch.load(tw_path, map_location='cpu')
        intermediates.append((v_tw.clone(), f'Tweedie(t={threshold})'))
        prev = v_tw

    # Final FWI
    print(f"\n[{ap_name}] Final FWI refinement", flush=True)
    final_path = os.path.join(d, 'final_fwi.pt')
    v_final = run_fwi(torch.clamp(prev, vel_min+1, vel_max-1).contiguous(),
                      final_path, prefix=f"{ap_name}-FinalFWI")
    intermediates.append((v_final.clone(), 'Final FWI'))

    # Per-approach progression plot
    vmin, vmax_p = v_true.min().item(), v_true.max().item()
    all_imgs = [(v_init, 'Smooth Init'), (v_fwi_tv, 'FWI+TV')] + intermediates + [(v_true, 'True')]
    n = len(all_imgs)
    fig, axes = plt.subplots(n, 1, figsize=(14, n*1.8), sharex=True, sharey=True)
    for ax, (img, title) in zip(axes, all_imgs):
        im = ax.imshow(img.detach().numpy().T, aspect='auto', cmap='seismic', vmin=vmin, vmax=vmax_p)
        ax.set_title(f'{ap_name}: {title}', fontsize=10, fontweight='bold')
        ax.set_ylabel('Depth')
    axes[-1].set_xlabel('Horizontal')
    fig.colorbar(im, ax=axes.tolist(), shrink=0.3, label='Velocity (m/s)')
    plt.tight_layout()
    plt.savefig(os.path.join(d, f'sgds_{ap_name}_progression.jpg'), dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved progression plot", flush=True)

    return {'sgds': prev, 'final_fwi': v_final}

# ============================================================
# RUN ALL APPROACHES
# ============================================================
# Run Ap2 (downsample+patch) — best approach for Sigbee2A
approaches = [
    ('ap2', patchify_ap2, fold_ap2),
]

results = {}
for name, pfn, ffn in approaches:
    results[name] = run_sgds(name, pfn, ffn)

# ============================================================
# Final comparison plot + metrics
# ============================================================
print(f"\n{'='*60}\nFinal Comparison\n{'='*60}", flush=True)

true_np = v_true.numpy()
data_range = true_np.max() - true_np.min()
vmin, vmax_p = v_true.min().item(), v_true.max().item()

items = [
    (v_init, 'Smooth Init (σ=40)'),
    (v_fwi_l2, 'FWI L2'),
    (v_fwi_tv, 'FWI+TV'),
]
for name in results:
    items.append((results[name]['final_fwi'], f'SGDS v3 {name.upper()} + Final FWI'))
items.append((v_true, 'True'))

fig, axes = plt.subplots(len(items), 1, figsize=(14, len(items)*2), sharex=True, sharey=True)
for ax, (img, title) in zip(axes, items):
    im = ax.imshow(img.detach().numpy().T, aspect='auto', cmap='seismic', vmin=vmin, vmax=vmax_p)
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_ylabel('Depth')
axes[-1].set_xlabel('Horizontal')
fig.colorbar(im, ax=axes.tolist(), shrink=0.4, label='Velocity (m/s)')
plt.tight_layout()
plt.savefig(os.path.join(base_dir, 'sgds_v3_comparison.jpg'), dpi=200, bbox_inches='tight')
plt.close()

# Metrics
all_models = {'FWI L2': v_fwi_l2, 'FWI+TV': v_fwi_tv}
for name in results:
    all_models[f'SGDS v3 {name.upper()}'] = results[name]['sgds']
    all_models[f'SGDS v3 {name.upper()}+FWI'] = results[name]['final_fwi']

print(f"\n{'Method':<20s}  {'PSNR':>7s}  {'SSIM':>6s}  {'MAE':>7s}  {'RMSE':>7s}")
print('-'*55)
for name, v in all_models.items():
    v_np = v.detach().numpy()
    mse = np.mean((v_np - true_np)**2)
    psnr = 10*np.log10(data_range**2/mse)
    s = ssim(true_np, v_np, data_range=data_range)
    mae = np.mean(np.abs(v_np - true_np))
    rmse = np.sqrt(mse)
    print(f'{name:<20s}  {psnr:7.2f}  {s:6.4f}  {mae:7.1f}  {rmse:7.1f}')

print(f"\nSaved: {base_dir}/sgds_v3_comparison.jpg")
print("ALL DONE!")
