# Efficient Single-Image Super-Resolution in PyTorch

This project provides a complete pipeline for training and evaluating an efficient, lightweight model for single-image super-resolution (SR). The model is inspired by the RFDN (Residual Feature Distillation Network) architecture, tailored for high performance (PSNR) while minimizing computational cost (FLOPs, parameters, runtime).

## Features

- **Efficient RFDN-style Model**: A lightweight and configurable student model using feature distillation, depthwise separable convolutions, and a lightweight SE attention mechanism.
- **Complete Training Pipeline**: Train models from scratch using standard datasets like DIV2K. Includes support for:
    - Cosine annealing with warmup
    - AdamW optimizer
    - Automatic Mixed Precision (AMP) for faster training
    - Two-stage loss: Charbonnier (smooth L1) followed by the addition of a VGG-based Perceptual loss.
- **Comprehensive Validation**: Evaluate trained models to get Y-channel PSNR, runtime (with outlier exclusion), FLOPs, and parameter counts. Results are saved to a summary CSV.
- **ONNX Export**: Export trained models to the ONNX format with dynamic axes, making them ready for deployment.
- **INT8 Quantization**: Post-training dynamic quantization to convert FP32 ONNX models to INT8 for even faster inference on CPUs.

## Project Structure

```
SR-Efficient/
├─ configs/                # YAML configuration files for different scales (sr_x4.yaml, sr_x2.yaml)
├─ src/                    # Source code
│  ├─ models/rfdn.py       # Core RFDN model implementation
│  ├─ datasets.py          # PyTorch Dataset for SR data loading and augmentation
│  ├─ losses.py            # Charbonnier and Perceptual loss functions
│  ├─ metrics.py           # Y-PSNR calculation logic
│  ├─ engine.py            # Core train and evaluation loops
│  ├─ export.py            # ONNX export script
│  └─ profiling.py         # Utilities for FLOPs/param counting and runtime measurement
├─ train.py                # Main script to start model training
├─ validate.py             # Script to validate a trained model and report metrics
├─ infer.py                # Script to run SR on a single image
├─ quantize_int8.py        # Script to convert an ONNX model to INT8
├─ requirements.txt        # Python package dependencies
└─ README.md               # This file
```

## Setup

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd SR-Efficient
    ```

2.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install the required packages:**
    ```bash
    pip install -r requirements.txt
    ```

## Data Placement

Place your datasets in the `data/` directory following this structure. You may need to create these folders.

-   **Training Data**: High-resolution images for training.
    ```
    data/DIV2K/HR/train/0001.png
    data/DIV2K/HR/train/0002.png
    ...
    ```
    *Update the `train_hr_dir` path in your `configs/*.yaml` file to point to this directory (or a list of directories).*

-   **Validation and Test Data**: Custom datasets provided for evaluation.
    ```
    data/custom_valid/image1.png
    data/custom_valid/image2.png
    ...
    data/custom_test/imageA.png
    data/custom_test/imageB.png
    ...
    ```

## Usage

All scripts are driven by the configuration files in the `configs/` directory.

### 1. Training

To start training, run `train.py` with the desired configuration file. Progress and checkpoints will be saved to the `outputs/` directory.

```bash
python train.py --config configs/sr_x4.yaml
```
The script will automatically resume from the latest checkpoint (`last.pth`) if one is found in the output directory.

### 2. Validation

To validate the best-performing checkpoint, run `validate.py`. This will calculate and print all metrics and save a summary to `outputs/metrics_summary.csv`.

```bash
python validate.py \
    --config outputs/rfdn_x4/config.yaml \
    --ckpt outputs/rfdn_x4/best.pth
```
*Note: The script uses the config file from the output directory to ensure the model architecture matches the checkpoint.*

### 3. Inference

To run super-resolution on a single image:

```bash
python infer.py \
    --config outputs/rfdn_x4/config.yaml \
    --ckpt outputs/rfdn_x4/best.pth \
    --input /path/to/your/low_res_image.png \
    --output /path/to/save/super_res_image.png
```

### 4. Export to ONNX

To convert a trained PyTorch checkpoint to an ONNX model with dynamic axes:

```bash
python -m src.export \
    --config outputs/rfdn_x4/config.yaml \
    --ckpt outputs/rfdn_x4/best.pth
```
This will create an `rfdn_x4.onnx` file in the same directory as the checkpoint.

### 5. Quantize to INT8

To perform post-training dynamic quantization on an exported ONNX model:

```bash
python quantize_int8.py \
    --input_model outputs/rfdn_x4/rfdn_x4.onnx
```
This will create an `rfdn_x4_int8.onnx` file.

## Results

Below are the expected performance metrics for the provided model configurations.

**Note**: The following values are **placeholders**. Run the `validate.py` script on your trained checkpoints to get the actual results.

| Model Config          | Scale | PSNR (dB) | Runtime (ms) | FLOPs (G) | Params (M) |
| --------------------- | :---: | :-------: | :----------: | :-------: | :--------: |
| RFDN (48c, 6b)        |  ×4   |  *27.50*  |    *45.0*    |  *12.5*   |   *0.55*   |
| RFDN (56c, 7b)        |  ×2   |  *31.20*  |    *20.0*    |   *9.8*   |   *0.95*   |

*PSNR evaluated on a custom validation set. Runtime measured on a single CPU core for a 180x320 LR input. FLOPs calculated for a 180x320 LR input.*
