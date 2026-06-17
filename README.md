# MedMNIST Classification

A PyTorch image classification pipeline for [MedMNIST](https://medmnist.com/) datasets, designed to run on Google Colab.

## Overview

`model_pipeline.ipynb` provides an end-to-end training and evaluation workflow. Switch between datasets and model architectures by changing a few config variables — no other code changes needed.

## Supported Datasets

| Flag | Task | Classes | Channels |
|------|------|---------|----------|
| `breastmnist` | Binary classification (malignant vs. benign) | 2 | Grayscale |
| `retinamnist` | Diabetic retinopathy severity grading | 5 | RGB |

Any other MedMNIST dataset can be used by changing `DATA_FLAG` — the pipeline adapts automatically.

## Supported Models

| `MODEL_NAME` | Architecture | Input |
|---|---|---|
| `None` | Custom CNN (3 conv layers) | Grayscale 50×50 |
| `'resnet18'` | ResNet-18 (pretrained, fine-tuned) | RGB 224×224 |

## Quickstart (Google Colab)

1. Open `model_pipeline.ipynb` in Colab
2. Mount Google Drive when prompted
3. Install dependencies (first cell runs `pip install medmnist`)
4. Edit the **Config** cell:
   ```python
   DATA_FLAG  = 'breastmnist'   # or 'retinamnist', etc.
   MODEL_NAME = 'resnet18'      # or None for custom CNN
   EPOCHS     = 10
   BATCH_SIZE = 64
   LOG_WANDB  = True            # set False to skip W&B logging
   ```
5. Run all cells

## Metrics

After each epoch, the pipeline evaluates on train, val, and test splits and reports:
- Accuracy, Precision, Recall, F1, AUC
- Confusion matrix
- Prediction grid visualization

Results are logged to [Weights & Biases](https://wandb.ai) if `LOG_WANDB = True`.

## Dependencies

```
torch
torchvision
medmnist
transformers
scikit-learn
wandb
matplotlib
tqdm
Pillow
```

All pre-installed on Colab except `medmnist`, which is installed in the first cell.
