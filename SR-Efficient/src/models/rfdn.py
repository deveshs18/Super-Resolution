"""
RFDN (Residual Feature Distillation Network) model implementation.
Inspired by the papers:
- "Residual Feature Distillation Network for Lightweight Image Super-Resolution" (https://arxiv.org/abs/2009.11551)
- "Image Matching across Wide Baselines: From Paper to Practice" (for the IMDN block structure)

This implementation is tailored for efficiency, using depthwise separable convolutions
and a lightweight SE block as requested.
"""
import torch
import torch.nn as nn

def get_activation(name: str):
    """Returns the specified activation layer."""
    if name.lower() == 'relu':
        return nn.ReLU(inplace=True)
    elif name.lower() == 'silu':
        return nn.SiLU(inplace=True)
    else:
        raise ValueError(f"Unsupported activation function: {name}")

class SELayer(nn.Module):
    """
    Lightweight Squeeze-and-Excitation (SE) block.
    Reduces channel dimension for efficiency.
    """
    def __init__(self, channel, reduction=8):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv_du(y)
        return x * y

class DepthwiseSeparableConv(nn.Module):
    """
    Depthwise Separable Convolution layer.
    A more efficient alternative to standard convolution.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True, act=None):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=bias)
        self.act = act

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        if self.act:
            x = self.act(x)
        return x

class RFDB(nn.Module):
    """
    Residual Feature Distillation Block. The core building block of RFDN.
    This version uses feature distillation and a residual connection.
    """
    def __init__(self, in_channels, distillation_rate=0.25, act_type='relu'):
        super(RFDB, self).__init__()
        self.distilled_channels = int(in_channels * distillation_rate)
        self.remaining_channels = int(in_channels - self.distilled_channels)

        act = get_activation(act_type)

        self.d1 = nn.Conv2d(in_channels, in_channels, 1, 1, 0)
        self.c1 = DepthwiseSeparableConv(in_channels, self.remaining_channels, 3, 1, 1, act=act)

        self.d2 = nn.Conv2d(self.remaining_channels, in_channels, 1, 1, 0)
        self.c2 = DepthwiseSeparableConv(self.remaining_channels, self.remaining_channels, 3, 1, 1, act=act)

        self.d3 = nn.Conv2d(self.remaining_channels, in_channels, 1, 1, 0)
        self.c3 = DepthwiseSeparableConv(self.remaining_channels, self.remaining_channels, 3, 1, 1, act=act)

        self.c4 = nn.Conv2d(self.remaining_channels, self.distilled_channels, 3, 1, 1)
        self.c5 = nn.Conv2d(self.distilled_channels * 4, in_channels, 1, 1, 0)
        self.se = SELayer(in_channels)

    def forward(self, x):
        distilled1 = self.d1(x)
        x_rem1 = self.c1(x)

        distilled2 = self.d2(x_rem1)
        x_rem2 = self.c2(x_rem1)

        distilled3 = self.d3(x_rem2)
        x_rem3 = self.c3(x_rem2)

        x_rem4 = self.c4(x_rem3)

        out = torch.cat([distilled1, distilled2, distilled3, x_rem4], dim=1)
        out = self.c5(out)
        out = self.se(out)
        return out + x

class RFDN(nn.Module):
    """
    The main RFDN model for single-image super-resolution.
    """
    def __init__(self, in_channels=3, out_channels=3, num_features=48, num_blocks=6, upscale=4, act_type='relu'):
        super(RFDN, self).__init__()
        self.upscale = upscale

        # Shallow Feature Extraction
        self.sfe = nn.Conv2d(in_channels, num_features, 3, 1, 1)

        # Residual Feature Distillation Blocks
        self.blocks = nn.ModuleList([RFDB(num_features, act_type=act_type) for _ in range(num_blocks)])

        # Global Feature Fusion
        self.gff_conv1 = nn.Conv2d(num_features * num_blocks, num_features, 1, 1, 0)
        self.gff_conv2 = nn.Conv2d(num_features, num_features, 3, 1, 1)

        # Upsampling module
        self.upsampler = nn.Sequential(
            nn.Conv2d(num_features, out_channels * (upscale ** 2), 3, 1, 1),
            nn.PixelShuffle(upscale)
        )

    def forward(self, x):
        # The RFDN paper has a slightly different forward pass than IMDN.
        # It uses concatenation of features from all blocks.
        sfe_out = self.sfe(x)

        block_features = []
        x_ = sfe_out
        for block in self.blocks:
            x_ = block(x_)
            block_features.append(x_)

        # This fusion part is inspired by how dense nets / persistent memory works
        fused = self.gff_conv1(torch.cat(block_features, 1))
        fused = self.gff_conv2(fused)

        # Global residual connection
        out = fused + sfe_out

        out = self.upsampler(out)
        return out

if __name__ == '__main__':
    # A simple test to verify the model's integrity.
    # Check parameters, FLOPs, and output shape.
    try:
        from ptflops import get_model_complexity_info
    except ImportError:
        print("ptflops not found. Skipping complexity analysis.")
        get_model_complexity_info = None

    # Test x4 model
    model_x4 = RFDN(num_features=48, num_blocks=6, upscale=4, act_type='silu')
    print("RFDN x4 (48 features, 6 blocks) Model Architecture:")
    # print(model_x4)

    lr_tensor = torch.randn(1, 3, 48, 48)
    hr_tensor = model_x4(lr_tensor)
    print(f"Input shape: {lr_tensor.shape}")
    print(f"Output shape: {hr_tensor.shape}")
    assert hr_tensor.shape == (1, 3, 192, 192)

    if get_model_complexity_info:
        macs, params = get_model_complexity_info(model_x4, (3, 180, 320), as_strings=True, print_per_layer_stat=False, verbose=False)
        print(f"x4 model | FLOPs: {macs} | Params: {params}")

    # Test x2 model
    model_x2 = RFDN(num_features=56, num_blocks=7, upscale=2)
    hr_tensor_x2 = model_x2(lr_tensor)
    print(f"\nInput shape for x2: {lr_tensor.shape}")
    print(f"Output shape for x2: {hr_tensor_x2.shape}")
    assert hr_tensor_x2.shape == (1, 3, 96, 96)

    if get_model_complexity_info:
        macs, params = get_model_complexity_info(model_x2, (3, 180, 320), as_strings=True, print_per_layer_stat=False, verbose=False)
        print(f"x2 model | FLOPs: {macs} | Params: {params}")

    print("\nModel integrity tests passed!")
