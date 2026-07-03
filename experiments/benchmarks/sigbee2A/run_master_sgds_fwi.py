import os, subprocess, shutil, numpy as np, torch
import torch.nn.functional as F
from torch.nn import Unfold, Fold
from scipy.ndimage import distance_transform_edt, gaussian_filter, label
from torchaudio.functional import biquad
from scipy.signal import butter
import deepwave
from deepwave import scalar
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, '/path/to/SGDS_FWI')
from loss import Wasserstein

device = torch.device('cuda')
base_dir = '/path/to/SGDS_FWI/sigbee2A'
out_dir = os.path.join(base_dir, 'sgds_deep_cascade_ap2_4300_exp')
os.makedirs(out_dir, exist_ok=True)

# ============================================================
# Parameters
# ============================================================
ny, nx, dx = 301, 801, 30.48
n_shots, d_source, first_source, source_depth = 40, 20, 1, 1
n_receivers_per_shot, d_receiver, first_receiver, receiver_depth = 200, 4, 1, 0
freq, nt, dt = 5, 500, 0.03
peak_time = 1.5 / freq
pml_width = [10, 10, 0, 10]
vel_min, vel_max = 1400.0, 5000.0
salt_vel = 4500.0
diff_vel_min, diff_vel_max = 1500.0, 4500.0
batch_size = 4

schedule = [300, 200, 150, 100, 50, 25]
noise_scale = 0.3
tv_weight = 1e-2

vdata = np.fromfile('/path/to/SGDS_FWI/sigsbee2A_resample.bin', dtype=np.float32)
v_true = torch.from_numpy((vdata.reshape((ny, nx), order='F') * 1000).T).contiguous().float()

v_seed_raw = torch.load(os.path.join(base_dir, 'w2_adam_exp', 'fwi_w2tv_2hz_30ep.pt'), map_location='cpu')

observed_data = (
    torch.from_file('/path/to/SGDS_FWI/small_sigsbee_data.bin',
                    size=n_shots*n_receivers_per_shot*nt)
    .reshape(n_shots, n_receivers_per_shot, nt)
).to(device)

def taper(x): return deepwave.common.cosine_taper_end(x, 100)
od = taper(observed_data)

sa = deepwave.wavelets.ricker(freq, nt, dt, peak_time).repeat(n_shots, 1, 1).to(device)
sl = torch.zeros(n_shots, 1, 2, dtype=torch.long, device=device)
sl[..., 1] = source_depth; sl[:, 0, 0] = torch.arange(n_shots) * d_source + first_source
rl = torch.zeros(n_shots, n_receivers_per_shot, 2, dtype=torch.long, device=device)
rl[..., 1] = receiver_depth
rl[:, :, 0] = (torch.arange(n_receivers_per_shot) * d_receiver + first_receiver).repeat(n_shots, 1)

w2_loss = Wasserstein(mode='W2', normalize='offset', norm_param=1.0).to(device)

# ============================================================
# Utilities
# ============================================================
class ContinuousFWIModel(torch.nn.Module):
    def __init__(self, init_v):
        super().__init__()
        self.m = torch.nn.Parameter(torch.logit((init_v - vel_min)/(vel_max - vel_min)))
    def forward(self):
        return torch.sigmoid(self.m) * (vel_max-vel_min) + vel_min

class LevelSetModel(torch.nn.Module):
    def __init__(self, phi_init, v_bg_init, k=1.0):
        super().__init__()
        self.k = k 
        self.phi = torch.nn.Parameter(phi_init.clone())
        self.v_bg_raw = torch.nn.Parameter(torch.logit((v_bg_init - vel_min) / (vel_max - vel_min)))
    
    def forward(self):
        H = torch.sigmoid(self.k * self.phi)
        v_bg = torch.sigmoid(self.v_bg_raw) * (vel_max - vel_min) + vel_min
        return salt_vel * H + v_bg * (1 - H)

def run_adam_burnin_ls_constraint_cc_4300(v_in, tag):
    sp = os.path.join(out_dir, f'adam_ls_dc_{tag}.pt')
    if os.path.exists(sp):
        print(f"  [{tag}] Cached constraint, loading...", flush=True)
        return torch.load(sp, map_location='cpu')

    c = 5
    sos = butter(5, c, fs=1/dt, output='sos')
    st = [torch.tensor(s).to(od.dtype).to(device) for s in sos]
    def filt(x): return biquad(biquad(biquad(x, *st[0]), *st[1]), *st[2])
    od_f = filt(od)

    # L2+TV only (no Level-Set)
    l2_loss = torch.nn.MSELoss()
    print(f"\n  [{tag}] L2+TV (30 ep)...", flush=True)

    model_c = ContinuousFWIModel(torch.clamp(v_in, vel_min+10, vel_max-10).clone().to(device)).to(device)
    opt_c = torch.optim.Adam(model_c.parameters(), lr=0.05)

    for ep in range(30):
        opt_c.zero_grad(); l = 0.0
        for b in range(0, n_shots, batch_size):
            e = min(b+batch_size, n_shots)
            out = scalar(model_c(), dx, dt, source_amplitudes=sa[b:e], source_locations=sl[b:e],
                         receiver_locations=rl[b:e], max_vel=5000, pml_width=pml_width, time_pad_frac=0.2)
            bl = 1e2 * l2_loss(filt(taper(out[-1])), od_f[b:e]) * (e-b)/n_shots
            bl.backward(); l += bl.item()

        tv = tv_weight * (torch.abs(model_c()[:,1:]-model_c()[:,:-1]).sum() + torch.abs(model_c()[1:,:]-model_c()[:-1,:]).sum()) / model_c().numel()
        tv.backward(); l += tv.item()

        torch.nn.utils.clip_grad_norm_(model_c.parameters(), max_norm=1.0)
        opt_c.step()
        if (ep+1) == 30: print(f"    L2+TV Loss: {l:.4e}", flush=True)

    v_out = model_c().detach().cpu()
    torch.save(v_out, sp)
    del model_c; torch.cuda.empty_cache()
    return v_out

# ---------- AP3 LOGIC (1 GLOBAL PATCH, FULL COMPRESSION TO 100x100) ----------
def patchify_ap3(v_input, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    v_img = v_input.T.unsqueeze(0).unsqueeze(0).float()
    ho, wo = v_img.shape[-2], v_img.shape[-1]
    vd = F.interpolate(v_img, size=(100, 100), mode='bilinear', align_corners=False)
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

def run_diffusion(ind, outd, t, mode='tweedie'):
    os.makedirs(outd, exist_ok=True)
    shutil.copy(os.path.join(ind, "meta.pt"), os.path.join(outd, "meta.pt"))
    fwimode = '3' if mode == 'sdedit' else '2'
    for f in sorted([x for x in os.listdir(ind) if x.endswith(".pt") and x.startswith("patch")]):
        op = os.path.join(outd, f)
        if not os.path.exists(op):
            env = os.environ.copy()
            env.update({'FWIMODE':fwimode, 'TRUE_NUM':'0', 'SDE_TIME_THRESHOLD':str(t), 'SDE_INPUT_PATCH':os.path.join(ind,f), 'DIFFUSION_OUT_PATH':op})
            subprocess.run(["python", "auto_eval.py"], env=env, cwd="/path/to/SGDS_FWI", capture_output=True)

# ============================================================
# Main Deep Cascade Loop
# ============================================================
print("\n--- Phase 1: Injecting Burn-In Level-Set Seed ---", flush=True)
progression = [(v_seed_raw, "Initial Native Burn-in LS Seed")]
prev = v_seed_raw

print("\n--- Phase 2: SGDS Deep Cascade (AP3 Global + Depth-Gradient Constraint) ---", flush=True)
for si, th in enumerate(schedule):
    tag = f"S{si+1}_t{th}"
    pd = os.path.join(out_dir, f'P_{tag}')
    nd = os.path.join(out_dir, f'N_{tag}')
    td = os.path.join(out_dir, f'T_{tag}')
    
    # 1. Prepare patches
    n_patches = patchify_ap3(prev, pd)
    
    # 2. Add noise if Tweedie, then diffuse
    if si == 0:
        print(f"\n  [{tag}] Diffusion Mode: SDEdit (AP3 global patch)", flush=True)
        run_diffusion(pd, td, th, mode='sdedit')
    else:
        print(f"\n  [{tag}] Diffusion Mode: Tweedie Plug-and-Play (AP3 global patch)", flush=True)
        os.makedirs(nd, exist_ok=True); shutil.copy(os.path.join(pd, "meta.pt"), os.path.join(nd, "meta.pt"))
        eta = noise_scale * (th / schedule[0])
        for pf in [x for x in os.listdir(pd) if x.endswith(".pt") and x.startswith("patch")]:
            p = torch.load(os.path.join(pd, pf), map_location='cpu')
            pn = 2.0*(p-diff_vel_min)/(diff_vel_max-diff_vel_min) - 1.0
            pn = pn + torch.randn_like(pn) * eta
            torch.save(torch.clamp((pn+1.0)/2.0*(diff_vel_max-diff_vel_min)+diff_vel_min, diff_vel_min, diff_vel_max), os.path.join(nd, pf))
        run_diffusion(nd, td, th, mode='tweedie')
        
    v_diff = fold_ap3(td)
    
    # 3. Connected-Component Setup!
    prev = run_adam_burnin_ls_constraint_cc_4300(v_diff, f"DataCtrl_{tag}")
    progression.append((prev.clone(), f'AP3 Phase (t={th}): Depth-Gradient Lock'))

progression.append((v_true, 'True Model'))

# Plotting
fig, axes = plt.subplots(len(progression), 1, figsize=(14, len(progression)*2.5), sharex=True, sharey=True)
vmin, vmax = v_true.min().item(), v_true.max().item()
for ax, (img, ttl) in zip(axes, progression):
    im = ax.imshow(img.numpy().T, aspect='auto', cmap='seismic', vmin=vmin, vmax=vmax)
    ax.set_title(ttl, fontsize=12, fontweight='bold'); ax.set_ylabel('Depth')
axes[-1].set_xlabel('Horizontal')
fig.colorbar(im, ax=axes.tolist(), shrink=0.4, label='Velocity (m/s)')
plt.savefig(os.path.join(out_dir, 'sgds_cc_cascade_master.jpg'), dpi=200, bbox_inches='tight')
print("\nSaved ultimate comparison to sgds_cc_cascade_master.jpg", flush=True)
