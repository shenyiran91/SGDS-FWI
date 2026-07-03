import os, numpy as np, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim

base_dir = '/path/to/SGDS_FWI/overthrust'
ap3_dir = os.path.join(base_dir, 'sgds_results/ap3_downsample_multi')

# Load files
v_true = torch.from_numpy(np.fromfile(os.path.join(base_dir, 'overthrust2D'), dtype=np.float32).reshape(801, 187)).float()
v_init = torch.load(os.path.join(base_dir, 'v_init_smooth.pt'), map_location='cpu')
v_fwi_l2 = torch.load(os.path.join(base_dir, 'inverted_velocity_overthrust_fwi_l2.pt'), map_location='cpu')
v_fwi_tv = torch.load(os.path.join(base_dir, 'inverted_velocity_overthrust_fwi_tv.pt'), map_location='cpu')
v_sgds_best = torch.load(os.path.join(ap3_dir, 'sgds_refined_fwi.pt'), map_location='cpu')

vmin, vmax = v_true.min().item(), v_true.max().item()

def get_metrics(pred, true):
    pred_np = pred.detach().cpu().numpy()
    true_np = true.detach().cpu().numpy()
    mse = np.mean((pred_np - true_np) ** 2)
    psnr = 10 * np.log10((vmax - vmin)**2 / mse) if mse > 0 else float('inf')
    s = ssim(pred_np, true_np, data_range=vmax - vmin)
    return psnr, s

panels = [
    (v_true, "True Model"),
    (v_init, "Initial Model (1D Gradient)"),
    (v_fwi_l2, "FWI L2 (Baseline)"),
    (v_fwi_tv, "FWI+TV (Tuned TV=1e-4)"),
    (v_sgds_best, "Best SGDS+FWI (Ap3 Refined)")
]

fig, axes = plt.subplots(5, 1, figsize=(12, 18), sharex=True, sharey=True)
fig.suptitle('Overthrust Inversion Limit Test: 1D Gradient Performance', fontsize=16, fontweight='bold', y=0.98)

axes = axes.flatten()

for i, (v, label) in enumerate(panels):
    ax = axes[i]
    if label == "True Model":
        title_str = label
    else:
        psnr, s = get_metrics(v, v_true)
        title_str = f"{label} (PSNR: {psnr:.2f} dB, SSIM: {s:.4f})"
        
    im = ax.imshow(v.detach().numpy().T, aspect='auto', cmap='nipy_spectral', vmin=vmin, vmax=vmax)
    ax.set_title(title_str, fontsize=12)
    ax.set_ylabel('Depth')

axes[-1].set_xlabel('Horizontal Distance')

# Colorbar
cbar_ax = fig.add_axes([0.15, 0.05, 0.7, 0.02])
fig.colorbar(im, cax=cbar_ax, orientation='horizontal', label='Velocity (m/s)')
plt.subplots_adjust(bottom=0.1)

outpath = os.path.join(base_dir, 'ultimate_overthrust_summary.jpg')
plt.savefig(outpath, dpi=250, bbox_inches='tight')
print(f"Saved to {outpath}")
