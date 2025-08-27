"""
Main training script for the SR-Efficient project.
This script orchestrates the training process based on a YAML configuration file.

Usage:
    python train.py --config configs/sr_x4.yaml
"""
import os
import yaml
import argparse
import logging
import shutil
from typing import Dict, Any

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler

from src.models.rfdn import RFDN
from src.datasets import SRDataset
from src.losses import CharbonnierLoss, PerceptualLoss
from src.engine import train_one_epoch, evaluate

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
log = logging.getLogger(__name__)

def main(config: Dict[str, Any]):
    """Main training function."""
    # --- Setup ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log.info(f"Using device: {device}")

    # Create output directory
    output_dir = os.path.join(config['system']['output_dir'], config['model']['name'])
    os.makedirs(output_dir, exist_ok=True)
    log.info(f"Output directory: {output_dir}")

    # Copy config file for reproducibility
    shutil.copy(args.config, os.path.join(output_dir, 'config.yaml'))

    # --- Safety Guard ---
    train_paths = config['data']['train_hr_dir']
    if isinstance(train_paths, str):
        train_paths = [train_paths]
    for path in train_paths:
        assert 'valid' not in path.lower(), f"Hard rule violation: Do not use validation sets for training. Path: {path}"
        assert 'test' not in path.lower(), f"Hard rule violation: Do not use test sets for training. Path: {path}"
    log.info("Safety guard passed: No 'valid' or 'test' in training paths.")

    # --- Data Loading ---
    log.info("Loading datasets...")
    train_dataset = SRDataset(
        hr_dir=config['data']['train_hr_dir'],
        scale=config['data']['scale'],
        patch_size=config['data']['patch_size'],
        is_train=True
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=True,
        num_workers=config['data']['num_workers'],
        pin_memory=True
    )
    # Validation loader is needed to find the best checkpoint
    valid_dataset = SRDataset(
        hr_dir=config['data']['valid_hr_dir'],
        scale=config['data']['scale'],
        patch_size=config['data']['patch_size'], # Ignored in non-train mode
        is_train=False
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=1, # Validate one image at a time
        num_workers=config['data']['num_workers'],
        shuffle=False
    )
    log.info(f"Training set: {len(train_dataset)} images | Validation set: {len(valid_dataset)} images.")

    # --- Model, Losses, Optimizer, Scheduler ---
    log.info("Initializing model and training components...")
    model = RFDN(
        in_channels=config['model']['in_channels'],
        out_channels=config['model']['out_channels'],
        num_features=config['model']['num_features'],
        num_blocks=config['model']['num_blocks'],
        upscale=config['data']['scale'],
        act_type=config['model']['act_type']
    ).to(device)

    charbonnier_loss = CharbonnierLoss(eps=config['loss']['charbonnier']['eps']).to(device)
    perceptual_loss = None
    if config['loss']['perceptual']['use']:
        perceptual_loss = PerceptualLoss(
            feature_layer=config['loss']['perceptual']['vgg_feature_layer'],
            device=device
        )

    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['training']['lr'],
        weight_decay=config['training']['weight_decay']
    )

    # Cosine annealing with warmup
    main_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['training']['epochs'] - config['training']['warmup_epochs'],
        eta_min=1e-7
    )

    scaler = GradScaler(enabled=config['training']['amp'])

    # --- Checkpoint Loading ---
    start_epoch = 1
    best_psnr = 0.0
    checkpoint_path = os.path.join(output_dir, 'last.pth')
    if os.path.exists(checkpoint_path):
        log.info(f"Resuming training from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_psnr = checkpoint.get('best_psnr', 0.0)
        # Note: Scheduler state is tricky with warmup. It's often simpler to just re-initialize.
        log.info(f"Resuming from epoch {start_epoch}, best PSNR so far: {best_psnr:.2f} dB")

    # --- Main Training Loop ---
    log.info("Starting training...")
    for epoch in range(start_epoch, config['training']['epochs'] + 1):
        # Warmup logic
        if epoch <= config['training']['warmup_epochs']:
            # Linearly increase LR from a small value to the base LR
            lr = config['training']['lr'] * (epoch / config['training']['warmup_epochs'])
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
        else:
            main_scheduler.step()

        current_lr = optimizer.param_groups[0]['lr']

        avg_loss = train_one_epoch(
            model, train_loader, optimizer, scaler,
            charbonnier_loss, perceptual_loss,
            epoch, config, device
        )
        log.info(f"Epoch {epoch}/{config['training']['epochs']} | Avg Loss: {avg_loss:.4f} | LR: {current_lr:.6f}")

        # --- Evaluation ---
        avg_psnr = evaluate(model, valid_loader, config['data']['scale'], device)
        log.info(f"Validation PSNR: {avg_psnr:.2f} dB")

        # --- Checkpointing ---
        is_best = avg_psnr > best_psnr
        if is_best:
            best_psnr = avg_psnr
            log.info(f"New best PSNR: {best_psnr:.2f} dB. Saving best checkpoint.")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'best_psnr': best_psnr
            }, os.path.join(output_dir, 'best.pth'))

        # Save last checkpoint
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_psnr': best_psnr
        }, checkpoint_path)

    log.info("Training complete.")
    log.info(f"Best validation PSNR achieved: {best_psnr:.2f} dB")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train an efficient SR model.")
    parser.add_argument('--config', type=str, required=True, help="Path to the YAML configuration file.")
    args = parser.parse_args()

    try:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        log.error(f"Configuration file not found at: {args.config}")
        exit(1)
    except yaml.YAMLError as e:
        log.error(f"Error parsing YAML file: {e}")
        exit(1)

    main(config)
