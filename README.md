# Benchmarking Classical and Transformer-Based Models for Cell Type Annotation in Single-Cell RNA Sequencing

[![Python 3.13](https://img.shields.io/badge/Python-3.13-green)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Status](https://img.shields.io/badge/Status-Under%20Revision-orange)
[![DOI](https://zenodo.org/badge/github/1246454801.svg)](https://doi.org/10.5281/zenodo.20341328)

## Overview

Code and results for the paper:

> **Benchmarking classical and Transformer-based models for cell type annotation in single-cell RNA sequencing: a leakage-free benchmarking study**
> Afrah Almalki, Asmaa Alshumrani, Walaa Alfahmi, Tahani M. Alsubait

All preprocessing that looks across cells (gene filter, HVG selection, scaling, PCA) and the Transformer pretraining are fitted on the training cells of each fold only. Hyperparameters are tuned on an inner split of the training cells.

Models compared (macro F1 is reported per tissue):

| Model | Description |
|---|---|
| HVG + LR / SVM | Logistic regression or linear SVM on 2000 scaled HVGs |
| PCA + LR / SVM | The same classifiers on 256 principal components |
| Random encoder + LR / SVM | Transformer encoder with random weights (no pretraining) |
| Pretrained encoder + LR / SVM | Transformer encoder pretrained by masked gene-value reconstruction inside each training fold (the LR version is the "probe", the SVM version the "hybrid") |
| Autoencoder + LR / SVM | Control: a plain autoencoder (no attention, no masking), pretrained inside each training fold |
| Shuffled-gene-order Transformer + LR / SVM | Control: the same Transformer, with the gene order randomly permuted in each fold |
| KNN, Random Forest | Classical baselines on HVGs |
| CellTypist | Established tool, retrained inside every training fold |

## Datasets

Tabula Sapiens **pancreas** (14140 cells, 19 classes after merging classes with fewer than 5 cells, 3 donors) and **liver**, from the [Tabula Sapiens Consortium](https://tabula-sapiens-portal.ds.czbiohub.org/) / CELLxGENE Discover.

For the transfer test we also use the human pancreas data of Baron et al. 2016 (GEO [GSE84133](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE84133), inDrop, 4 donors, 8569 cells).

Data files are not included because of their size. Download them and set the paths in the notebooks.

## Evaluation

- Pancreas: repeated stratified 5-fold cross-validation (2 repeats), leave-one-donor-out (TSP1, TSP9), and 5 pretraining seeds on one fixed split.
- Liver: stratified 5-fold cross-validation and leave-one-donor-out.
- Controls (notebook 03): the autoencoder and the shuffled-gene-order Transformer, run on the same pancreas folds and seeds as notebook 01, so the comparison is paired.
- Transfer (notebook 04): models trained once on all Tabula Sapiens pancreas cells and tested on Baron. This is a single train/test split, so it is described without significance tests. The Baron labels are matched to the Tabula Sapiens classes by a fixed mapping (`LABEL_MAP` in the notebook); five Baron classes with no match are not scored.
- Statistics: Nadeau-Bengio corrected resampled t-test with Holm correction.

The main results tables are in `results/` (`Paper_tables.xlsx` and CSV files, including per-class F1 for both tissues). The extra analyses are also there: confusion matrices, per-class precision and recall with confidence intervals, macro F1 without the merged Rare_Other class, the control results, and the Baron transfer results.

## Repository structure

```
scrna-cell-type-annotation/
├── README.md
├── LICENSE
├── notebook/
│   ├── 01_pancreas_leakage_free_benchmark.ipynb   # pancreas: CV, donor-held-out, seed variability
│   ├── 02_liver_and_celltypist.ipynb               # liver (MODE='tissue2') and CellTypist on pancreas (MODE='pancreas_celltypist')
│   ├── 03_controls_autoencoder_gene_order.ipynb    # autoencoder and shuffled-gene-order controls (needs the outputs of notebook 01)
│   └── 04_transfer_to_baron.ipynb                  # train on Tabula Sapiens pancreas, test on Baron
├── results/                                        # result tables, per-class CSVs and extra analyses
└── figures/                                        # figures of the paper and additional files
```

## How to run

The notebooks were developed on **Google Colab** (NVIDIA T4 GPU) and use Google Drive paths.

1. Open a notebook in Colab with a T4 GPU runtime.
2. Download the data files and put them in your Drive. For Baron, download `GSE84133_RAW.tar` from GEO and convert the four human files to one `.h5ad` file (see the first cells of notebook 04).
3. Edit the paths in the Settings cell of each notebook. In notebook 02 the liver file is called `ts_tissue2.h5ad`. Notebook 03 needs the output folder of notebook 01 (`PART1_DIR`).
4. Run the cells in order. Finished folds are saved, so after a disconnect run the cells again and they continue. Set `QUICK_TEST = True` for a short dry run.

The Transformer is seeded in every fold (the seed is saved with the results), so runs can be repeated.

## Environment

- Platform: Google Colab (NVIDIA T4 GPU), Linux
- Python 3.13
- Scanpy 1.13.1
- PyTorch 2.14.1
- scikit-learn 1.6.1
- CellTypist

## License

Released under the [MIT License](LICENSE).

## Citation

If you use this code, please cite the paper and the archived release:

- This version (v2.1.0): https://doi.org/10.5281/zenodo.25630344
- All versions: https://doi.org/10.5281/zenodo.20341328
