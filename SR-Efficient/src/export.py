"""
ONNX export script for the SR-Efficient project.
This script loads a trained PyTorch model and exports it to the ONNX format
with dynamic axes for variable input image sizes.

Usage:
    python -m src.export --config outputs/rfdn_x4/config.yaml --ckpt outputs/rfdn_x4/best.pth
"""
import os
import yaml
import argparse
import logging

import torch
import onnx
import onnxruntime

from src.models.rfdn import RFDN

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
log = logging.getLogger(__name__)

def main(config, args):
    """Main export function."""
    device = torch.device('cpu') # ONNX export is best done on CPU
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

    # --- ONNX Export ---
    # Prepare output path
    output_dir = args.output_dir if args.output_dir else os.path.dirname(args.ckpt)
    os.makedirs(output_dir, exist_ok=True)
    onnx_path = os.path.join(output_dir, f"{config['model']['name']}.onnx")

    # Create a dummy input with dynamic axes
    dummy_input = torch.randn(1, 3, 128, 128, device=device)
    dynamic_axes = {
        'input': {2: 'height', 3: 'width'},
        'output': {2: 'height', 3: 'width'}
    }

    log.info(f"Exporting model to ONNX at: {onnx_path}")
    try:
        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            opset_version=17,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes=dynamic_axes,
            export_params=True
        )
        log.info("ONNX export successful.")
    except Exception as e:
        log.error(f"ONNX export failed: {e}")
        return

    # --- Verification ---
    log.info("Verifying the exported ONNX model...")
    try:
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        log.info("ONNX model check passed.")

        # Test with ONNX Runtime
        ort_session = onnxruntime.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])

        # Prepare a different-sized input to test dynamic axes
        test_input = torch.randn(1, 3, 180, 320, device=device)
        ort_inputs = {ort_session.get_inputs()[0].name: test_input.cpu().numpy()}
        ort_outs = ort_session.run(None, ort_inputs)

        output_tensor = ort_outs[0]
        scale = config['data']['scale']
        expected_shape = (1, 3, 180 * scale, 320 * scale)

        log.info(f"ONNX runtime test input shape: {test_input.shape}")
        log.info(f"ONNX runtime test output shape: {output_tensor.shape}")

        assert output_tensor.shape == expected_shape, \
            f"Shape mismatch! Expected {expected_shape}, got {output_tensor.shape}"
        log.info("ONNX model verification successful. Dynamic axes are working.")

    except Exception as e:
        log.error(f"ONNX model verification failed: {e}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Export a trained SR model to ONNX.")
    parser.add_argument('--config', type=str, required=True, help="Path to the model's YAML config file.")
    parser.add_argument('--ckpt', type=str, required=True, help="Path to the trained model checkpoint.")
    parser.add_argument('--output_dir', type=str, help="Directory to save the ONNX file.")
    args = parser.parse_args()

    try:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    except Exception as e:
        log.error(f"Error loading config file: {e}")
        exit(1)

    main(config, args)
