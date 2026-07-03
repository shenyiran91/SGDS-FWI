import torch
from denoising_diffusion_pytorch.denoising_diffusion_pytorch import num_to_groups, Trainer, Unet, GaussianDiffusion
from torchvision import transforms as T, utils
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import io
import hydra
from omegaconf import DictConfig
import os

# Configurable velocity range via env vars (backward-compatible defaults)
_DIFF_VEL_MIN = float(os.environ.get('DIFF_VEL_MIN', 1500.0093994140625))
_DIFF_VEL_MAX = float(os.environ.get('DIFF_VEL_MAX', 4500.0))

def reverse_linear_transform(normalized_data):
    data = (normalized_data + 1.0) / 2.0 * (_DIFF_VEL_MAX - _DIFF_VEL_MIN) + _DIFF_VEL_MIN
    return data

def linear_transform(data):
    normalized_data = (data - _DIFF_VEL_MIN) / (_DIFF_VEL_MAX - _DIFF_VEL_MIN) * 2.0 - 1.0
    return normalized_data

def reverse_linear_transform_m(normalized_data):
    d_max = 4335.0
    d_min = 3265.0
    data = ((normalized_data + 1.0) / 2.0) * (d_max - d_min) + d_min
    return data

def plot_png(fwimode, num_true, all_images, num_of_pics, path_folder, label='last'):
    data1 = np.load('/path/to/GeoFWI_data/geofwi.npy')
    v_true = torch.tensor(data1[num_true, :, :])

    if label == 'last':
        num_of_pics = 1
        # Use last available image — works for both multi-timestep (SDEdit) and single (Tweedie)
        if all_images.ndim == 2:
            out_v = torch.from_numpy(all_images)
        elif all_images.shape[0] == 1:
            out_v = torch.from_numpy(all_images[0])
        else:
            out_v = torch.from_numpy(all_images[-1, :, :])
        out_path = os.environ.get('DIFFUSION_OUT_PATH', f'/path/to/SGDS_FWI/fwi{fwimode}_idx{num_true}.pt')
        torch.save(out_v, out_path)
        print(f"Saved inference output to {out_path}")

@hydra.main(config_path="config", config_name="config")
def main(cfg: DictConfig):
    model = Unet(
        dim=64,
        channels=1,
        dim_mults=(1, 2, 8),
        flash_attn=False
    )
    
    fwimode = int(os.environ.get('FWIMODE', 4))
    
    diffusion = GaussianDiffusion(
        model,
        image_size=100,
        timesteps=1000,
        sampling_timesteps=250,
        auto_normalize=False,
        is_working_with_fwi=fwimode,
        **cfg
    )

    trainer = Trainer(
        diffusion_model=diffusion, 
        results_folder=cfg.result_folder_path, 
        folder=cfg.training_data_path, 
        train_batch_size=16
    )

    checkpoint_num = int(os.environ.get('CHECKPOINT_NUM', 300))
    trainer.load(checkpoint_num)
    
    if fwimode in [2, 3]:  # Both Tweedie (2) and SDEdit (3) need input_patch
        input_patch_path = os.environ.get('SDE_INPUT_PATCH', None)
        if input_patch_path is not None:
            # We must load and linear_transform it because these modes take it in the [-1, 1] range!
            raw_input = torch.load(input_patch_path, map_location='cuda' if torch.cuda.is_available() else 'cpu')
            patch_norm = linear_transform(raw_input).unsqueeze(0).unsqueeze(0)
            trainer.ema.ema_model.input_patch = patch_norm.to(diffusion.device)
            print(f"Loaded input patch for {'Tweedie' if fwimode==2 else 'SDEdit'} from {input_patch_path}")

    # Override the index from config with TRUE_NUM env var so that
    # setup_simulation() loads the correct ground truth & observed data
    true_num = int(os.environ.get('TRUE_NUM', cfg.get('index', 9206)))
    diffusion.index = true_num
    trainer.ema.ema_model.index = true_num  # EMA model is used during sampling!
    
    # Configurable SDEdit time threshold (default 250)
    sde_threshold = int(os.environ.get('SDE_TIME_THRESHOLD', 250))
    diffusion.sde_time_threshold = sde_threshold
    trainer.ema.ema_model.sde_time_threshold = sde_threshold
    
    batches = num_to_groups(1, 1)
    all_images_list = list(map(lambda n: trainer.ema.ema_model.sample(batch_size=n), batches))

    all_images = torch.cat(all_images_list, dim=0)
    all_images = all_images.squeeze(0).squeeze(1).detach().cpu().numpy()
    all_images = reverse_linear_transform(all_images)

    true_num = int(os.environ.get('TRUE_NUM', 9206))
    path_folder = '/path/to/SGDS_FWI'
    plot_png(fwimode, true_num, all_images, 1, path_folder, label='last')

if __name__ == "__main__":
    main()
