"""
Utility functions for model profiling and runtime measurement.
- FLOPs/Parameter counting using ptflops.
- Inference runtime measurement with outlier exclusion.
"""
import time
import logging
import torch
import numpy as np

from src.models.rfdn import RFDN

# Attempt to import ptflops
try:
    from ptflops import get_model_complexity_info
    PTFLOPS_AVAILABLE = True
except ImportError:
    PTFLOPS_AVAILABLE = False

log = logging.getLogger(__name__)

def profile_model(model: RFDN, device: torch.device) -> (float, float):
    """
    Calculates FLOPs and parameters of the model using ptflops.

    Args:
        model: The model to profile.
        device: The device the model is currently on.

    Returns:
        A tuple of (FLOPs in G, Parameters in M). Returns (-1, -1) if ptflops is not available.
    """
    if not PTFLOPS_AVAILABLE:
        log.warning("ptflops not found. Skipping model complexity analysis.")
        return -1.0, -1.0

    # ptflops expects input resolution of LR image.
    # We use a common reference size for consistent reporting.
    ref_input_size = (3, 180, 320)

    # ptflops needs the model on the CPU.
    original_device = next(model.parameters()).device
    macs, params = get_model_complexity_info(
        model.cpu(), ref_input_size, as_strings=False,
        print_per_layer_stat=False, verbose=False
    )
    model.to(original_device) # Move model back

    flops_g = macs / 1e9
    params_m = params / 1e6

    log.info(f"Model Complexity (for LR input {ref_input_size}):")
    log.info(f"  - FLOPs: {flops_g:.2f} G")
    log.info(f"  - Parameters: {params_m:.2f} M")

    return flops_g, params_m

def measure_runtime(model: RFDN, lr_tensor: torch.Tensor, device: torch.device) -> float:
    """
    Measures the inference runtime for a single image, excluding outliers.
    Performs warmup runs before measurement.

    Args:
        model: The model to benchmark.
        lr_tensor: An example low-resolution input tensor.
        device: The device to run on.

    Returns:
        The average runtime in milliseconds (ms).
    """
    warmup_runs = 10
    measure_runs = 50 # Must be > 10 for outlier exclusion (5 top, 5 bottom)

    if measure_runs <= 10:
        raise ValueError("measure_runs must be greater than 10 for outlier exclusion.")

    timings = []
    model.eval()

    with torch.no_grad():
        # Warm-up
        for _ in range(warmup_runs):
            _ = model(lr_tensor)

        if str(device) == 'cuda':
            torch.cuda.synchronize()

        # Measurement
        for _ in range(measure_runs):
            start_time = time.perf_counter()
            _ = model(lr_tensor)
            if str(device) == 'cuda':
                torch.cuda.synchronize()
            end_time = time.perf_counter()
            timings.append((end_time - start_time) * 1000) # Store in ms

    # Exclude top 5 and bottom 5 outliers
    sorted_timings = sorted(timings)
    core_timings = sorted_timings[5:-5]
    return np.mean(core_timings)
