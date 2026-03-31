# Fake Speech Detection using Deep Learning

A deep learning pipeline for detecting AI-generated / deepfake speech using cochleogram spectral images.

## Overview

This project trains a binary classifier to distinguish **real** vs **fake** speech samples by treating audio as visual data (cochleograms) and applying image classification techniques enhanced with attention mechanisms.

## What It Does

- **Input**: Cochleogram images derived from audio recordings
- **Task**: Binary classification — Real (0) vs Fake (1)
- **Output**: Per-sample fakeness scores with full evaluation metrics

## Model

A ResNet18 backbone enhanced with:
- **CBAM** (Channel + Spatial Attention) on deeper layers
- **Non-Local Attention** for long-range feature dependencies
- Single-channel (grayscale) input support

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| EER (%) | Equal Error Rate — primary anti-spoofing metric |
| AUC | Area Under ROC Curve |
| Accuracy@EER | Accuracy at the EER operating threshold |
| MCC | Matthews Correlation Coefficient |
| FAR@FRR=1% / 5% | False Accept Rate at fixed False Reject Rate |

All metrics reported with **95% Bootstrap Confidence Intervals**.

## Visualizations

- ROC Curve
- DET Curve (publication-grade, normal deviate scale)
- Confusion Matrix
- Bar chart of key metrics

## Dataset

Expects a folder structure compatible with `ImageFolder`:
```
dataset/
├── fake/
└── real/
```
Split: 70% train / 15% val / 15% test (random split).

## Requirements

```
torch torchvision scikit-learn scipy matplotlib seaborn tqdm torchinfo
```
