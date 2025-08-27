"""
Post-Training Quantization script for the SR-Efficient project.
Converts a trained FP32 ONNX model to an INT8 model using ONNX Runtime's
dynamic quantization capabilities.

Usage:
    python quantize_int8.py \
        --input_model outputs/rfdn_x4/rfdn_x4.onnx
"""
import os
import argparse
import logging
import numpy as np

import onnx
import onnxruntime
from onnxruntime.quantization import quantize_dynamic, QuantType

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
log = logging.getLogger(__name__)

def verify_quantization(fp32_model_path: str, int8_model_path: str):
    """
    Verifies the quantized model by comparing its output to the FP32 model.
    """
    log.info("Verifying quantization...")

    # Create a random input
    dummy_input = np.random.rand(1, 3, 112, 112).astype(np.float32)

    # Inference with FP32 model
    try:
        fp32_session = onnxruntime.InferenceSession(fp32_model_path, providers=['CPUExecutionProvider'])
        fp32_inputs = {fp32_session.get_inputs()[0].name: dummy_input}
        fp32_outs = fp32_session.run(None, fp32_inputs)
        fp32_output = fp32_outs[0]
        log.info("FP32 model inference successful.")
    except Exception as e:
        log.error(f"Failed to run FP32 model: {e}")
        return

    # Inference with INT8 model
    try:
        int8_session = onnxruntime.InferenceSession(int8_model_path, providers=['CPUExecutionProvider'])
        int8_inputs = {int8_session.get_inputs()[0].name: dummy_input}
        int8_outs = int8_session.run(None, int8_inputs)
        int8_output = int8_outs[0]
        log.info("INT8 model inference successful.")
    except Exception as e:
        log.error(f"Failed to run INT8 model: {e}")
        return

    # Compare outputs
    mse = np.mean((fp32_output - int8_output) ** 2)
    log.info(f"Mean Squared Error between FP32 and INT8 outputs: {mse:.6f}")

    if mse > 1e-3: # Threshold can be adjusted
        log.warning("Quantized model output differs significantly from the FP32 model.")
    else:
        log.info("Quantization verification passed. Outputs are similar.")


def main(args):
    """Main quantization function."""
    input_model_path = args.input_model
    if not os.path.exists(input_model_path):
        log.error(f"Input ONNX model not found at: {input_model_path}")
        return

    if args.output_model:
        output_model_path = args.output_model
    else:
        base, ext = os.path.splitext(input_model_path)
        output_model_path = f"{base}_int8{ext}"

    log.info(f"Starting dynamic quantization...")
    log.info(f"  - Input model: {input_model_path}")
    log.info(f"  - Output model: {output_model_path}")

    try:
        quantize_dynamic(
            model_input=input_model_path,
            model_output=output_model_path,
            weight_type=QuantType.QInt8,
            per_channel=True, # Recommended for conv layers
            reduce_range=False,
            op_types_to_quantize=['Conv', 'MatMul']
        )
        log.info("Dynamic quantization completed successfully.")
    except Exception as e:
        log.error(f"An error occurred during quantization: {e}")
        return

    # Verify the output
    if os.path.exists(output_model_path):
        verify_quantization(input_model_path, output_model_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Quantize a FP32 ONNX model to INT8.")
    parser.add_argument('--input_model', type=str, required=True, help="Path to the input FP32 ONNX model.")
    parser.add_argument('--output_model', type=str, help="Path to save the quantized INT8 model. Defaults to '{input}_int8.onnx'.")
    args = parser.parse_args()

    main(args)
