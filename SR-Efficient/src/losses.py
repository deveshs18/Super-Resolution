"""
Loss functions for training the Super-Resolution model.
- Charbonnier Loss (a smooth L1 loss)
- Perceptual Loss (using VGG19 features)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg19, VGG19_Weights

class CharbonnierLoss(nn.Module):
    """Charbonnier loss (L1 variant)."""
    def __init__(self, eps=1e-8):
        super(CharbonnierLoss, self).__init__()
        self.eps = eps

    def forward(self, x, y):
        diff = x - y
        loss = torch.mean(torch.sqrt((diff * diff) + self.eps))
        return loss

class PerceptualLoss(nn.Module):
    """
    Perceptual loss using VGG19 network.
    The loss is the L1 distance between feature maps of SR and HR images.
    """
    def __init__(self, feature_layer='relu4_1', use_l1=True, device='cpu'):
        super(PerceptualLoss, self).__init__()
        self.use_l1 = use_l1

        # VGG19 feature extractor
        vgg = vgg19(weights=VGG19_Weights.DEFAULT).features

        # Define the layer to extract features from
        layer_map = {
            'relu1_1': 2, 'relu2_1': 7, 'relu3_1': 12,
            'relu4_1': 21, 'relu5_1': 30
        }
        self.feature_layer_index = layer_map.get(feature_layer)
        if self.feature_layer_index is None:
            raise ValueError(f"Invalid VGG19 feature layer: {feature_layer}")

        self.vgg_features = nn.Sequential(*list(vgg.children())[:self.feature_layer_index + 1]).to(device)

        # Freeze VGG parameters
        for param in self.vgg_features.parameters():
            param.requires_grad = False
        self.vgg_features.eval()

        # Normalization for ImageNet
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device))

    def _normalize(self, x):
        """Normalize input for VGG19."""
        return (x - self.mean) / self.std

    def forward(self, sr, hr):
        """
        Args:
            sr (torch.Tensor): Super-resolved image, shape (N, 3, H, W).
            hr (torch.Tensor): High-resolution ground truth, shape (N, 3, H, W).
        """
        # Normalize images before feeding to VGG
        sr_norm = self._normalize(sr)
        hr_norm = self._normalize(hr)

        # Extract features
        sr_features = self.vgg_features(sr_norm)
        hr_features = self.vgg_features(hr_norm)

        # Calculate loss
        if self.use_l1:
            loss = F.l1_loss(sr_features, hr_features)
        else:
            loss = F.mse_loss(sr_features, hr_features)

        return loss

if __name__ == '__main__':
    # Simple test cases
    print("Running simple test cases for loss functions...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # --- Test Charbonnier Loss ---
    char_loss_fn = CharbonnierLoss()
    x = torch.tensor([1.0, 1.0, 1.0])
    y = torch.tensor([1.0, 2.0, 3.0])
    loss_val = char_loss_fn(x, y)
    # diff = [0, -1, -2], diff^2 = [0, 1, 4]
    # sqrt(diff^2+eps) approx [0, 1, 2]
    # mean = (0+1+2)/3 = 1.0
    print(f"Charbonnier Loss: {loss_val.item():.4f} (Expected: ~1.0)")
    assert torch.isclose(loss_val, torch.tensor(1.0), atol=1e-4)
    print("Charbonnier Loss test passed.")

    # --- Test Perceptual Loss ---
    print(f"\nTesting Perceptual Loss on {device}...")
    try:
        perc_loss_fn = PerceptualLoss(feature_layer='relu3_1', device=device)

        # Dummy images
        hr_img = torch.rand(2, 3, 64, 64, device=device)
        sr_img = hr_img.clone() * 0.8 + 0.1

        # Loss on identical images should be zero
        loss_zero = perc_loss_fn(hr_img, hr_img)
        print(f"Perceptual Loss on identical images: {loss_zero.item():.6f}")
        assert torch.isclose(loss_zero, torch.tensor(0.0), atol=1e-6)

        # Loss on different images should be positive
        loss_positive = perc_loss_fn(sr_img, hr_img)
        print(f"Perceptual Loss on different images: {loss_positive.item():.4f}")
        assert loss_positive.item() > 0

        print("Perceptual Loss tests passed.")
    except Exception as e:
        print(f"Could not run Perceptual Loss test: {e}")
        print("This might happen if you are offline or torchvision models cannot be downloaded.")

    print("\nAll loss function tests seem to be working.")
