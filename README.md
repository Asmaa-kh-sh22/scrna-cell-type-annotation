# Benchmarking Classical and Transformer-Based Models for Cell Type Annotation in Single-Cell RNA Sequencing

[![Python 3.12](https://img.shields.io/badge/Python-3.12-green)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Status](https://img.shields.io/badge/Status-Under%20Review-orange)
[![DOI](https://zenodo.org/badge/github/1246454801.svg)](https://doi.org/10.5281/zenodo.20341328)

## Overview

This repository contains the code for the paper:

> **Benchmarking Classical and Transformer-Based Models for Cell Type Annotation in Single-Cell RNA Sequencing**
> Afrah Sulaih AL-Malki, Asmaa Khalid AL-Shumrani, Walaa Salim AL-Fahmi, Tahani M. Alsubait

We benchmark four models across three categories, plus an ablation baseline, for automated cell type annotation in scRNA-seq data:

| Model | Category |
|---|---|
| K-Nearest Neighbors (KNN) | Classical ML |
| Random Forest (RF) | Classical ML |
| SVM on raw HVGs | Ablation Baseline |
| Self-Supervised Transformer | Deep Learning |
| Transformer + SVM (Hybrid) | Hybrid |

## Dataset

We use the **Tabula Sapiens pancreas dataset** (`ts_pancreas.h5ad`), available from the [Tabula Sapiens Consortium](https://tabula-sapiens-portal.ds.czbiohub.org/).

- 14,140 cells × 61,759 genes
- 23 cell types with pronounced class imbalance

> The dataset file is not included in this repository due to its size. Download it and place it at:
> `data/ts_pancreas.h5ad`

## Results

Stratified 5-fold cross-validation, mean ± standard deviation:

| Model | Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) |
|---|---|---|---|---|
| KNN (cosine, k=15) | 0.954 ± 0.003 | 0.714 ± 0.038 | 0.666 ± 0.028 | 0.673 ± 0.028 |
| Random Forest (400 trees) | 0.967 ± 0.003 | 0.676 ± 0.025 | 0.674 ± 0.022 | 0.673 ± 0.023 |
| SVM on raw HVGs (ablation) | 0.950 ± 0.002 | 0.750 ± 0.052 | 0.728 ± 0.038 | 0.732 ± 0.045 |
| Transformer (self-supervised) | 0.950 ± 0.004 | 0.761 ± 0.062 | 0.858 ± 0.063 | 0.776 ± 0.056 |
| **Transformer + SVM (Hybrid)** | 0.963 ± 0.001 | **0.802 ± 0.069** | 0.800 ± 0.049 | **0.792 ± 0.054** |

Wilcoxon signed-rank tests (5 folds): Hybrid vs KNN and Hybrid vs Random Forest, W = 0, p = 0.0625 (the minimum achievable with 5 folds); Hybrid vs Transformer, W = 3, p = 0.3125 (not significant).

## Reproducibility

The Transformer encoder is pretrained from a random initialization and is not seeded, so its results (and the hybrid's, which uses its embeddings) vary slightly between runs. The table above reports one complete run.

## Repository Structure

```
scrna-cell-type-annotation/
│
├── README.md
├── LICENSE
├── requirements.txt
├── notebook/
│   └── Cell_type_annotation.ipynb    # Full Colab notebook (recommended)
├── 01_load_explore.py                # Data loading and exploration
├── 02_preprocessing.py               # Filtering, normalization, HVG selection
├── 03_knn_rf_cv.py                   # KNN and Random Forest with 5-fold CV
├── 04_transformer.py                 # Self-supervised Transformer pretraining
├── 05_hybrid_transformer_svm.py      # Hybrid Transformer + SVM model
└── 06_ablation_svm_raw.py            # SVM on raw HVGs ablation baseline
```

## How to Run

### Google Colab (Recommended)
Open `notebook/Cell_type_annotation.ipynb` directly in Google Colab with a T4 GPU runtime.

**Note**: This code is designed for Google Colab and requires Google Drive for dataset access. Local execution is not supported without modifying the file paths and removing Colab-specific imports.

## Environment

- Platform: Google Colab (NVIDIA T4 GPU), Linux
- Python 3.12
- Scanpy v1.12.1, AnnData v0.12.16
- PyTorch v2.11.0
- Scikit-learn v1.6.1

## License

This project is released under the [MIT License](LICENSE).

## Citation

If you use this pipeline, please cite:
Zenodo DOI: https://doi.org/10.5281/zenodo.20341328
