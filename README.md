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
| Transformer (self-supervised) | 0.950 ± 0.002 | 0.748 ± 0.046 | **0.838 ± 0.044** | 0.763 ± 0.039 |
| **Transformer + SVM (Hybrid)** | 0.964 ± 0.002 | **0.791 ± 0.061** | 0.785 ± 0.046 | **0.776 ± 0.046** |

Wilcoxon signed-rank tests (5 folds): Hybrid vs KNN and Hybrid vs Random Forest, W = 0, p = 0.0625 (the minimum achievable with 5 folds).

## Reproducibility

The Transformer encoder is pretrained from a random initialization and is not seeded, so its results (and the hybrid's, which uses its embeddings) vary slightly between runs. KNN, Random Forest and the SVM baseline use a fixed seed (42) for the cross-validation splits. The table above reports the run used in the paper.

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

This code was developed and tested on **Google Colab**. It uses Colab-specific features (Google Drive mounting and `/content/` paths), so local execution is not supported without editing the file paths and removing the `google.colab` imports.

### Google Colab (Recommended)
1. Open `notebook/Cell_type_annotation.ipynb` in Google Colab with a T4 GPU runtime.
2. Download the dataset (see above) and upload it to `data/ts_pancreas.h5ad` in the Colab Files panel.
3. Also copy the dataset to your Google Drive at `MyDrive/Single-Cell Annotation Dataset/ts_pancreas.h5ad`. Later cells of the notebook load it from there.
4. Run all cells and allow Drive access when asked. The Transformer checkpoint is saved to `MyDrive/transformer_checkpoint.pt`.

### Python scripts
The `.py` scripts (`01`–`06`) are exported from the notebook, in the same order. They contain Colab and Google Drive paths (for example `/content/drive` in `01_load_explore.py` and `/content/transformer_encoder.pt` in `04_transformer.py`). Update these paths before running them anywhere other than Colab.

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
