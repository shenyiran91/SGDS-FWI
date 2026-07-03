import os
import torch
import numpy as np
from skimage.metrics import structural_similarity as ssim

ny, nx = 301, 801
vdata = np.fromfile('/path/to/SGDS_FWI/sigsbee2A_resample.bin', dtype=np.float32)
v_true = vdata.reshape((ny, nx), order='F') * 1000

v_ls = torch.load('/path/to/SGDS_FWI/sigbee2A/sgds_w2_ls_final/w2_ls_prior.pt', map_location='cpu').numpy()
if v_ls.shape != v_true.shape:
    v_ls = v_ls.T

v_sgds = torch.load('/path/to/SGDS_FWI/sigbee2A/sgds_w2_ls_final/final_fwi.pt', map_location='cpu').numpy()
if v_sgds.shape != v_true.shape:
    v_sgds = v_sgds.T

def compute(pred):
    mse = np.mean((pred - v_true)**2)
    drange = v_true.max() - v_true.min()
    psnr = 10 * np.log10(drange**2 / mse)
    s = ssim(v_true, pred, data_range=drange)
    return psnr, s

p1, s1 = compute(v_ls)
p2, s2 = compute(v_sgds)
print(f"LowFreq W2 -> Level-Set: PSNR={p1:.2f}, SSIM={s1:.4f}")
print(f"W2 -> Level-Set -> SGDS: PSNR={p2:.2f}, SSIM={s2:.4f}")
