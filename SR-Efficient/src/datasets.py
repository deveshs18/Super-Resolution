"""
PyTorch Dataset and DataLoader for the Super-Resolution task.
Handles loading HR images, on-the-fly LR generation, and data augmentation.
"""
import os
import glob
import random
import warnings
from typing import List, Dict, Tuple

import cv2
import torch
import numpy as np
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

class SRDataset(Dataset):
    """
    A generic dataset for single-image super-resolution.
    It supports on-the-fly LR generation and augmentations.

    Args:
        hr_dir (str): Path to the directory with high-resolution images.
        scale (int): The super-resolution scale factor.
        patch_size (int): The size of the HR patch to be cropped. During validation,
                          this is ignored and the full image is used.
        is_train (bool): If True, applies random cropping and augmentations.
    """
    def __init__(self, hr_dir: str, scale: int, patch_size: int, is_train: bool):
        super(SRDataset, self).__init__()
        self.hr_dir = hr_dir
        self.scale = scale
        self.patch_size = patch_size
        self.is_train = is_train

        # Safety guard: prevent training on validation sets
        if is_train and ('valid' in hr_dir.lower() or 'test' in hr_dir.lower()):
            warnings.warn(f"Warning: Training on a directory named '{os.path.basename(hr_dir)}'. "
                          "This is not recommended. Make sure this is not a validation or test set.")

        self.hr_image_files: List[str] = sorted(glob.glob(os.path.join(self.hr_dir, '*.png')))
        if not self.hr_image_files:
            raise FileNotFoundError(f"No .png images found in {self.hr_dir}")

    def __len__(self) -> int:
        return len(self.hr_image_files)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        # Load HR image
        hr_path = self.hr_image_files[index]
        # cv2 loads as BGR, uint8
        hr_image = cv2.imread(hr_path, cv2.IMREAD_COLOR)
        hr_image = cv2.cvtColor(hr_image, cv2.COLOR_BGR2RGB) # BGR -> RGB

        if self.is_train:
            # During training, get a random patch
            hr_patch = self._get_patch(hr_image)
        else:
            # During validation, use the full image
            hr_patch = hr_image

        # Convert to tensor and normalize to [0, 1]
        hr_tensor = self._to_tensor(hr_patch)

        # Generate LR tensor via bicubic downsampling
        lr_h, lr_w = hr_tensor.shape[1] // self.scale, hr_tensor.shape[2] // self.scale
        # Unsqueeze to add batch dimension for interpolate
        lr_tensor = F.interpolate(
            hr_tensor.unsqueeze(0),
            size=(lr_h, lr_w),
            mode='bicubic',
            align_corners=False
        ).squeeze(0)

        if self.is_train:
            # Apply augmentations to both LR and HR tensors
            lr_tensor, hr_tensor = self._augment(lr_tensor, hr_tensor)

        return {'lr': lr_tensor, 'hr': hr_tensor}

    def _get_patch(self, hr_image: np.ndarray) -> np.ndarray:
        """Crops a random patch from the HR image."""
        h, w, _ = hr_image.shape

        # Ensure the image is large enough
        if h < self.patch_size or w < self.patch_size:
            # If too small, pad it
            pad_h = max(0, self.patch_size - h)
            pad_w = max(0, self.patch_size - w)
            hr_image = np.pad(hr_image, ((0, pad_h), (0, pad_w), (0, 0)), 'reflect')
            h, w, _ = hr_image.shape

        # Get random top-left corner
        top = random.randint(0, h - self.patch_size)
        left = random.randint(0, w - self.patch_size)

        hr_patch = hr_image[top:top + self.patch_size, left:left + self.patch_size, :]
        return hr_patch

    @staticmethod
    def _augment(lr: torch.Tensor, hr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Applies random flips and rotations."""
        # Random horizontal flip
        if random.random() < 0.5:
            lr, hr = torch.flip(lr, [2]), torch.flip(hr, [2])
        # Random vertical flip
        if random.random() < 0.5:
            lr, hr = torch.flip(lr, [1]), torch.flip(hr, [1])
        # Random 90-degree rotation
        k = random.randint(0, 3)
        if k > 0:
            lr, hr = torch.rot90(lr, k, [1, 2]), torch.rot90(hr, k, [1, 2])
        return lr, hr

    @staticmethod
    def _to_tensor(img: np.ndarray) -> torch.Tensor:
        """Converts a numpy array (H, W, C) to a tensor (C, H, W) in [0, 1]."""
        # HWC to CHW, and normalize to [0, 1]
        tensor = torch.from_numpy(img.transpose((2, 0, 1))).float() / 255.0
        return tensor

if __name__ == '__main__':
    # A simple test to verify the dataset implementation.
    # This requires some dummy data to be present.
    print("Running a test for SRDataset...")

    # Create a dummy dataset directory
    DUMMY_DIR = 'data/dummy_hr'
    os.makedirs(DUMMY_DIR, exist_ok=True)

    # Create a dummy image (256x256)
    dummy_hr_image = np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)
    cv2.imwrite(os.path.join(DUMMY_DIR, 'dummy.png'), dummy_hr_image)

    # Test training mode
    try:
        train_dataset = SRDataset(
            hr_dir=DUMMY_DIR,
            scale=4,
            patch_size=192,
            is_train=True
        )
        print(f"Found {len(train_dataset)} images for training.")

        sample = train_dataset[0]
        lr, hr = sample['lr'], sample['hr']

        print(f"HR patch shape: {hr.shape}") # Should be (3, 192, 192)
        print(f"LR patch shape: {lr.shape}") # Should be (3, 48, 48)

        assert hr.shape == (3, 192, 192)
        assert lr.shape == (3, 48, 48)
        assert hr.max() <= 1.0 and hr.min() >= 0.0
        assert lr.max() <= 1.0 and lr.min() >= 0.0
        print("Train dataset shapes and values are correct.")

        # Test validation mode
        val_dataset = SRDataset(
            hr_dir=DUMMY_DIR,
            scale=4,
            patch_size=192, # Should be ignored
            is_train=False
        )
        sample_val = val_dataset[0]
        lr_val, hr_val = sample_val['lr'], sample_val['hr']

        print(f"Validation HR shape: {hr_val.shape}") # Should be (3, 256, 256)
        print(f"Validation LR shape: {lr_val.shape}") # Should be (3, 64, 64)
        assert hr_val.shape == (3, 256, 256)
        assert lr_val.shape == (3, 64, 64)
        print("Validation dataset shapes are correct.")

        # Test safety guard
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                _ = SRDataset(hr_dir='data/custom_valid', scale=4, patch_size=128, is_train=True)
                assert len(w) == 1
                assert "Warning: Training on a directory named" in str(w[-1].message)
                print("Safety guard warning was triggered correctly.")
        except FileNotFoundError:
            print("Skipping safety guard test as 'data/custom_valid' does not exist.")

    except Exception as e:
        print(f"An error occurred during testing: {e}")
    finally:
        # Clean up dummy files
        import shutil
        if os.path.exists(DUMMY_DIR):
            shutil.rmtree(DUMMY_DIR)
            # also remove the parent if it is empty
            if not os.listdir('data'):
                os.rmdir('data')

    print("\nSRDataset tests completed.")
