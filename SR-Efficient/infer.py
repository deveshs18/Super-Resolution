"""
Inference script for the SR-Efficient project.
Runs a trained model on a single low-resolution image to produce a super-resolved output.

Usage:
    python infer.py \
        --config outputs/rfdn_x4/config.yaml \
        --ckpt outputs/rfdn_x4/best.pth \
        --input /path/to/lr_image.png \
        --output /path/to/sr_image.png
"""
import os
import yaml
import argparse
import logging

import torch
import cv2
import numpy as np

from src.models.rfdn import RFDN

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
log = logging.getLogger(__name__)

def preprocess(image_path: str, device: torch.device) -> torch.Tensor:
    """Loads and preprocesses an image for inference."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Input image not found at: {image_path}")

    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Could not read image from: {image_path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(img.transpose((2, 0, 1))).float() / 255.0
    img_tensor = img_tensor.unsqueeze(0).to(device) # Add batch dim and move to device
    return img_tensor

def postprocess(tensor: torch.Tensor) -> np.ndarray:
    """Converts an output tensor back to a savable image format."""
    tensor = tensor.squeeze(0).clamp(0.0, 1.0).cpu().detach().numpy()
    tensor = (tensor.transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
    return cv2.cvtColor(tensor, cv2.COLOR_RGB2BGR)


def main(config, args):
    """Main inference function."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log.info(f"Using device: {device}")

    # --- Model Initialization and Loading ---
    model_config = config['model']
    data_config = config['data']

    # Optional scale check
    if args.scale and args.scale != data_config['scale']:
        log.warning(f"Provided --scale ({args.scale}) does not match config scale ({data_config['scale']}). Using config scale.")

    model = RFDN(
        in_channels=model_config['in_channels'],
        out_channels=model_config['out_channels'],
        num_features=model_config['num_features'],
        num_blocks=model_config['num_blocks'],
        upscale=data_config['scale'],
        act_type=model_config['act_type']
    ).to(device)

    if not os.path.exists(args.ckpt):
        log.error(f"Checkpoint not found at: {args.ckpt}")
        return

    checkpoint = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(checkpoint.get('model_state_dict', checkpoint))
    model.eval()
    log.info(f"Loaded model from {args.ckpt}")

    # --- Inference ---
    log.info(f"Running inference on {args.input}...")
    lr_tensor = preprocess(args.input, device)

    with torch.no_grad():
        sr_tensor = model(lr_tensor)

    # --- Save Output ---
    sr_image = postprocess(sr_tensor)

    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    cv2.imwrite(args.output, sr_image)
    log.info(f"Super-resolved image saved to: {args.output}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run inference with a trained SR model.")
    parser.add_argument('--config', type=str, required=True, help="Path to the model's YAML config file.")
    parser.add_argument('--ckpt', type=str, required=True, help="Path to the trained model checkpoint.")
    parser.add_argument('--input', type=str, required=True, help="Path to the low-resolution input image.")
    parser.add_argument('--output', type=str, required=True, help="Path to save the super-resolved output image.")
    parser.add_argument('--scale', type=int, help="Optional: SR scale factor for verification.")
    args = parser.parse_args()

    try:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    except Exception as e:
        log.error(f"Error loading config file: {e}")
        exit(1)

    main(config, args)
