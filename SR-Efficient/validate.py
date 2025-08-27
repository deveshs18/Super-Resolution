"""
Validation script for the SR-Efficient project.
This script loads a trained model, evaluates its performance (PSNR, runtime) on
specified datasets, calculates complexity (FLOPs, params), and saves a summary.

Usage:
    python validate.py --config outputs/rfdn_x4/config.yaml --ckpt outputs/rfdn_x4/best.pth
"""
import os
import yaml
import argparse
import logging
import csv
from datetime import datetime
from typing import Dict, Any, List

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

from src.models.rfdn import RFDN
from src.datasets import SRDataset
from src.metrics import calculate_psnr
from src.profiling import profile_model, measure_runtime

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
log = logging.getLogger(__name__)

def main(config: Dict[str, Any], args: argparse.Namespace):
    """Main validation function."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log.info(f"Using device: {device}")

    # --- Model Initialization and Loading ---
    model = RFDN(
        in_channels=config['model']['in_channels'],
        out_channels=config['model']['out_channels'],
        num_features=config['model']['num_features'],
        num_blocks=config['model']['num_blocks'],
        upscale=config['data']['scale'],
        act_type=config['model']['act_type']
    ).to(device)

    if not os.path.exists(args.ckpt):
        log.error(f"Checkpoint not found at: {args.ckpt}")
        return

    checkpoint = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(checkpoint.get('model_state_dict', checkpoint))
    model.eval()
    log.info(f"Loaded model from {args.ckpt}")

    # --- Profiling and Runtime Measurement ---
    flops_g, params_m = profile_model(model, device)

    log.info("Measuring stable model runtime...")
    # Use a representative LR input size for consistent runtime measurement
    ref_lr_tensor = torch.randn(1, 3, 180, 320, device=device)
    final_runtime = measure_runtime(model, ref_lr_tensor, device)
    log.info(f"Stable runtime measured: {final_runtime:.3f} ms")


    # --- PSNR Evaluation ---
    all_psnrs: List[float] = []

    for test_dir in args.test_sets:
        if not os.path.isdir(test_dir):
            log.warning(f"Test directory not found: {test_dir}. Skipping.")
            continue

        log.info(f"Evaluating PSNR on dataset: {test_dir}")
        dataset = SRDataset(
            hr_dir=test_dir,
            scale=config['data']['scale'],
            patch_size=0, # Not used
            is_train=False
        )
        dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

        if len(dataloader) == 0:
            log.warning(f"No images found in {test_dir}. Skipping.")
            continue

        dir_psnrs: List[float] = []

        for batch in tqdm(dataloader, desc=f"Evaluating {os.path.basename(test_dir)}"):
            lr_img, hr_img = batch['lr'].to(device), batch['hr'].to(device)

            # Get model output
            with torch.no_grad():
                sr_img = model(lr_img)
            sr_img.clamp_(0.0, 1.0)

            # Calculate PSNR
            psnr = calculate_psnr(sr_img, hr_img, shave_border=config['data']['scale'])
            dir_psnrs.append(psnr)

        avg_dir_psnr = np.mean(dir_psnrs)
        log.info(f"Results for {test_dir}: PSNR: {avg_dir_psnr:.2f} dB")

        all_psnrs.extend(dir_psnrs)

    # --- Final Summary ---
    if not all_psnrs:
        log.error("No images were evaluated. Cannot generate a summary.")
        return

    final_psnr = np.mean(all_psnrs)

    log.info("-" * 40)
    log.info("Overall Performance Summary")
    log.info(f"  - Average PSNR: {final_psnr:.3f} dB")
    log.info(f"  - Average Runtime: {final_runtime:.3f} ms")
    log.info(f"  - FLOPs: {flops_g:.2f} G")
    log.info(f"  - Parameters: {params_m:.2f} M")
    log.info("-" * 40)

    # --- Save to CSV ---
    summary_path = os.path.join(config['system']['output_dir'], 'metrics_summary.csv')
    write_header = not os.path.exists(summary_path)

    with open(summary_path, 'a', newline='') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(['scale', 'psnr', 'runtime_ms', 'flops_g', 'params_m', 'config_name', 'timestamp'])

        writer.writerow([
            config['data']['scale'],
            f"{final_psnr:.3f}",
            f"{final_runtime:.3f}",
            f"{flops_g:.2f}",
            f"{params_m:.2f}",
            config['model']['name'],
            datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        ])
    log.info(f"Results saved to {summary_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Validate a trained SR model.")
    parser.add_argument('--config', type=str, required=True, help="Path to the model's YAML config file.")
    parser.add_argument('--ckpt', type=str, required=True, help="Path to the trained model checkpoint.")
    parser.add_argument('--test_sets', nargs='+', default=['data/custom_valid', 'data/custom_test'],
                        help="List of directories to evaluate on.")
    args = parser.parse_args()

    try:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    except Exception as e:
        log.error(f"Error loading config file: {e}")
        exit(1)

    main(config, args)
