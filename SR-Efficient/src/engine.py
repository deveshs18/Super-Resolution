"""
Core training and evaluation engine for the SR project.
Contains functions for a single training epoch and a validation loop.
"""
import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm
import logging

from src.models.rfdn import RFDN
from src.losses import CharbonnierLoss, PerceptualLoss
from src.metrics import calculate_psnr

# Setup basic logging
log = logging.getLogger(__name__)

def train_one_epoch(
    model: RFDN,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    charbonnier_loss: CharbonnierLoss,
    perceptual_loss: PerceptualLoss,
    current_epoch: int,
    config: dict,
    device: torch.device
) -> float:
    """
    Trains the model for one epoch.

    Args:
        model: The super-resolution model.
        dataloader: The training DataLoader.
        optimizer: The optimizer.
        scaler: The GradScaler for AMP.
        charbonnier_loss: The primary pixel-wise loss function.
        perceptual_loss: The perceptual loss function.
        current_epoch: The current epoch number (1-based).
        config: The configuration dictionary.
        device: The device to train on.

    Returns:
        The average loss for the epoch.
    """
    model.train()
    total_loss = 0.0

    # Get loss config
    loss_config = config['loss']
    use_amp = config['training']['amp']
    grad_clip_norm = config['training']['grad_clip_norm']
    add_perceptual = loss_config['perceptual']['use'] and current_epoch > loss_config['perceptual']['start_epoch']

    pbar = tqdm(dataloader, desc=f"Epoch {current_epoch} [Training]", leave=False)
    for batch in pbar:
        lr_imgs, hr_imgs = batch['lr'].to(device), batch['hr'].to(device)

        optimizer.zero_grad()

        with autocast(enabled=use_amp):
            sr_imgs = model(lr_imgs)

            # Calculate primary loss
            c_loss = charbonnier_loss(sr_imgs, hr_imgs)
            loss = c_loss

            # Add perceptual loss if applicable
            if add_perceptual:
                p_loss = perceptual_loss(sr_imgs, hr_imgs)
                loss += p_loss * loss_config['perceptual']['weight']

        # Backward pass
        scaler.scale(loss).backward()

        # Gradient clipping
        if grad_clip_norm > 0:
            scaler.unscale_(optimizer) # Unscale gradients before clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(dataloader)


@torch.no_grad()
def evaluate(
    model: RFDN,
    dataloader: DataLoader,
    scale: int,
    device: torch.device
) -> float:
    """
    Evaluates the model on a validation set.

    Args:
        model: The super-resolution model.
        dataloader: The validation DataLoader.
        scale: The upscaling factor, used for border shaving in PSNR.
        device: The device to evaluate on.

    Returns:
        The average Y-PSNR score over the validation set.
    """
    model.eval()
    total_psnr = 0.0

    pbar = tqdm(dataloader, desc="[Validation]", leave=False)
    for batch in pbar:
        lr_imgs, hr_imgs = batch['lr'].to(device), batch['hr'].to(device)

        sr_imgs = model(lr_imgs)

        # Clamp output to valid [0, 1] range before PSNR calculation
        sr_imgs.clamp_(0.0, 1.0)

        psnr = calculate_psnr(sr_imgs, hr_imgs, shave_border=scale, use_y_channel=True)
        total_psnr += psnr
        pbar.set_postfix(psnr=f"{psnr:.2f} dB")

    return total_psnr / len(dataloader)


if __name__ == '__main__':
    # This script is not meant to be run directly.
    # The functions are imported and used by train.py.
    print("This is the engine script. It provides `train_one_epoch` and `evaluate` functions.")
    print("To run training, please use `train.py`.")
