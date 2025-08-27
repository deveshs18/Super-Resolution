"""
Evaluation metrics for Super-Resolution.
- Y-PSNR (Peak Signal-to-Noise Ratio on the Y channel of YCbCr)
"""
import torch
import torch.nn.functional as F
import numpy as np

def rgb_to_ycbcr(tensor: torch.Tensor) -> torch.Tensor:
    """
    Convert an RGB image tensor to YCbCr.
    Input tensor is expected to be in range [0, 1].
    Y channel is calculated using the standard formula for SR.
    """
    # Y = 0.299*R + 0.587*G + 0.114*B (standard for video)
    # More precise one used in MATLAB's rgb2ycbcr:
    # Y = 16 + 65.481*R + 128.553*G + 24.966*B
    # For simplicity and consistency with common SR literature, we use the float version.
    r = tensor[:, 0, :, :]
    g = tensor[:, 1, :, :]
    b = tensor[:, 2, :, :]

    y = 0.299 * r + 0.587 * g + 0.114 * b
    return y.unsqueeze(1) # Return as (N, 1, H, W)

def calculate_psnr(
    img1: torch.Tensor,
    img2: torch.Tensor,
    shave_border: int,
    use_y_channel: bool = True
) -> float:
    """
    Calculate PSNR between two images.
    Args:
        img1, img2: Tensors of shape (N, C, H, W) with values in range [0, 1].
        shave_border: Number of pixels to shave from each border.
        use_y_channel: If True, calculates PSNR on the Y channel of YCbCr.
                       Otherwise, calculates on the input tensor directly (e.g., RGB).
    """
    if img1.shape != img2.shape:
        raise ValueError(f"Input images must have the same shape. Got {img1.shape} and {img2.shape}")

    if use_y_channel:
        # Convert to Y channel
        img1 = rgb_to_ycbcr(img1)
        img2 = rgb_to_ycbcr(img2)

    # Shave borders
    if shave_border > 0:
        img1 = img1[..., shave_border:-shave_border, shave_border:-shave_border]
        img2 = img2[..., shave_border:-shave_border, shave_border:-shave_border]

    # Calculate MSE
    mse = F.mse_loss(img1, img2)

    if mse == 0:
        return float('inf')

    # PSNR formula
    # Data range is 1.0 for [0, 1] normalized images.
    return 10.0 * torch.log10(1.0 / mse).item()


if __name__ == '__main__':
    # Simple test case
    print("Running a simple test case for PSNR calculation...")

    # Create two dummy images
    hr_img = torch.rand(1, 3, 128, 128)
    sr_img = hr_img * 0.9 + 0.1 # Slightly different

    # Test case 1: Perfect match
    psnr_inf = calculate_psnr(hr_img, hr_img, shave_border=4)
    print(f"PSNR on identical images: {psnr_inf}")
    assert psnr_inf == float('inf')

    # Test case 2: Noisy image
    psnr_val = calculate_psnr(hr_img, sr_img, shave_border=4)
    print(f"PSNR on different images: {psnr_val:.2f} dB")
    assert 20.0 < psnr_val < 40.0

    # Test case 3: RGB PSNR
    psnr_rgb = calculate_psnr(hr_img, sr_img, shave_border=4, use_y_channel=False)
    print(f"PSNR on RGB channels: {psnr_rgb:.2f} dB")
    assert psnr_rgb > 0

    # Test with a known value if possible.
    # Create a black and a gray image
    black = torch.zeros(1, 3, 32, 32)
    gray = torch.full((1, 3, 32, 32), 0.5)

    # Y channel of black is 0. Y channel of gray (0.5, 0.5, 0.5) is 0.5.
    # MSE = (0.5 - 0)^2 = 0.25
    # PSNR = 10 * log10(1 / 0.25) = 10 * log10(4) = 6.02 dB
    expected_psnr = 6.02
    psnr_known = calculate_psnr(black, gray, shave_border=0, use_y_channel=True)
    print(f"PSNR on black vs gray: {psnr_known:.2f} dB (Expected: ~{expected_psnr:.2f} dB)")
    assert np.isclose(psnr_known, expected_psnr, atol=0.01)

    print("\nAll metric tests passed!")
