import os, numpy as np, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.ndimage import gaussian_filter

base_dir = '/path/to/SGDS_FWI/marmousi'
res_dir = os.path.join(base_dir, 'sgds_results')

# Load True Model
vdata = np.fromfile(os.path.join(base_dir, '../vel.rsf@'), dtype=np.float32)
vdata = vdata.reshape((321, 921), order='F') * 1000
v_true = torch.from_numpy(vdata.T).contiguous().float()

# Recreate initial smooth model exactly as in fwi.py
v_init = torch.tensor(1/gaussian_filter(1/v_true.numpy(), 80)).float()

# Baselines
v_fwi_l2 = torch.load(os.path.join(base_dir, 'inverted_velocity_multi_marmousi_fwi_init80_l2.pt'), map_location='cpu')
v_fwi_tv = torch.load(os.path.join(base_dir, 'inverted_velocity_multi_marmousi_fwi_init80_tv.pt'), map_location='cpu')

# SGDS Approaches
v_ap1 = torch.load(os.path.join(res_dir, 'ap1_direct_patch', 'final_fwi.pt'), map_location='cpu')
v_ap2 = torch.load(os.path.join(res_dir, 'ap2_downsample_single', 'step4_fwi.pt'), map_location='cpu')
v_ap3 = torch.load(os.path.join(res_dir, 'ap3_downsample_multi', 'step4_fwi.pt'), map_location='cpu')
v_ap4 = torch.load(os.path.join(res_dir, 'ap4_columnwise', 'final_fwi.pt'), map_location='cpu')

vmin, vmax = v_true.min().item(), v_true.max().item()

def get_metrics(pred):
    pred_np = pred.detach().cpu().numpy()
    true_np = v_true.detach().cpu().numpy()
    mse = np.mean((pred_np - true_np) ** 2)
    psnr = 10 * np.log10((vmax - vmin)**2 / mse) if mse > 0 else float('inf')
    return psnr

def format_title(base_name, v):
    psnr = get_metrics(v)
    return f"{base_name}\n(PSNR: {psnr:.2f} dB)"

# 4x2 Layout
col1 = [
    (v_init, format_title("Initial Smooth Model (σ=80)", v_init)),
    (v_fwi_l2, format_title("FWI L2 (Standard Physics)", v_fwi_l2)),
    (v_fwi_tv, format_title("FWI+TV (Regularization Baseline)", v_fwi_tv)),
    (v_true, "True Velocity Model\n(Ground Truth)")
]

col2 = [
    (v_ap1, format_title("SGDS Ap1 (Direct Patch)", v_ap1)),
    (v_ap2, format_title("SGDS Ap2 (Downsample Single)", v_ap2)),
    (v_ap3, format_title("SGDS Ap3 (Downsample Multi)", v_ap3)),
    (v_ap4, format_title("SGDS Ap4 (Columnwise)", v_ap4))
]

fig, axes = plt.subplots(4, 2, figsize=(18, 14), sharex=True, sharey=True)
fig.suptitle('Robustness of SGDS vs. Standard FWI: Marmousi Degradation Recovery', fontsize=20, fontweight='bold', y=0.98)

cmap_str = 'seismic'

for row in range(4):
    for col in range(2):
        ax = axes[row, col]
        v_tensor, title = col1[row] if col == 0 else col2[row]
        
        im = ax.imshow(v_tensor.detach().numpy().T, aspect='auto', cmap=cmap_str, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=14, fontweight='semibold', pad=10)
        
        if col == 0:
            ax.set_ylabel('Depth (Grid Points)', fontsize=12)
        if row == 3:
            ax.set_xlabel('Horizontal Distance (Grid Points)', fontsize=12)
            
        # Draw explanatory dashed boxes for column 2
        if col == 1:
            ny_dim, nx_dim = v_tensor.T.shape
            if "Ap1" in title:
                # 100x100 patches directly
                ax.add_patch(patches.Rectangle((150, 50), 100, 100, linewidth=2, edgecolor='lime', facecolor='none', linestyle='--'))
                ax.add_patch(patches.Rectangle((220, 100), 100, 100, linewidth=2, edgecolor='cyan', facecolor='none', linestyle='--'))
            elif "Ap2" in title:
                # One massive box covering everything
                ax.add_patch(patches.Rectangle((5, 5), nx_dim-10, ny_dim-10, linewidth=3, edgecolor='lime', facecolor='none', linestyle='--'))
                ax.text(20, 30, "Scaled to\nSingle 100x100 Patch", color='white', fontsize=11, fontweight='bold', ha='left', va='top', bbox=dict(facecolor='black', alpha=0.5, edgecolor='none'))
            elif "Ap3" in title:
                # Low-res multi-patch (effectively 200x200 in real dimension)
                ax.add_patch(patches.Rectangle((400, 20), 200, 200, linewidth=2, edgecolor='lime', facecolor='none', linestyle='--'))
                ax.add_patch(patches.Rectangle((550, 100), 200, 200, linewidth=2, edgecolor='cyan', facecolor='none', linestyle='--'))
            elif "Ap4" in title:
                # Column-wise slicing (100 width vertical strips)
                ax.add_patch(patches.Rectangle((300, 0), 100, ny_dim, linewidth=2, edgecolor='lime', facecolor='none', linestyle='--'))
                ax.add_patch(patches.Rectangle((420, 0), 100, ny_dim, linewidth=2, edgecolor='cyan', facecolor='none', linestyle='--'))

# Colormap bar
cbar_ax = fig.add_axes([0.15, 0.05, 0.7, 0.02])
cbar = fig.colorbar(im, cax=cbar_ax, orientation='horizontal')
cbar.set_label('Acoustic Velocity (m/s)', fontsize=14, fontweight='semibold')
cbar.ax.tick_params(labelsize=12)

plt.subplots_adjust(top=0.90, bottom=0.12, left=0.08, right=0.95, hspace=0.35, wspace=0.1)

outpath = os.path.join(base_dir, 'marmousi_summary_figure.jpg')
plt.savefig(outpath, dpi=300, bbox_inches='tight')
print(f"Saved completed figure to {outpath}")
