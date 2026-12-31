# Industrial Anomaly Detection on VisA

A normal-only industrial anomaly detection study using the **PCB1** and **Capsules** categories from the VisA dataset. The project uses a frozen DINOv2 feature extractor and a patch-level nearest-neighbour memory bank to identify anomalous images.

The experiments were developed and executed in **Google Colab with a GPU runtime**. This repository contains the final notebook, fixed split CSV files, exported experiment results, and a two-page technical report.

> **Scope:** This is an experimental evaluation, not a production-ready inspection system. The observed defect miss rates are too high for autonomous accept/reject decisions. Human inspection must be retained.

## Project overview

The pipeline follows these steps:

1. Acquire the VisA dataset and extract the PCB1 and Capsules categories.
2. Audit image counts, annotations, and dataset paths.
3. Retain the official test split and create normal-only training and validation splits using seeds 42, 123, and 2027.
4. Extract patch-level features using a frozen DINOv2 ViT-S/14 model (`timm` model: `vit_small_patch14_dinov2.lvd142m`).
5. Build category-specific FAISS nearest-neighbour memory banks from normal training images.
6. Calculate image-level anomaly scores and select operating thresholds from normal validation data.
7. Evaluate the baseline, denser memory banks, brightness and blur perturbations, split integrity, and false-negative cases.

## Dataset

- **Dataset:** VisA (Visual Anomaly)
- **Official source:** [Amazon Science Spot-the-Difference / VisA](https://github.com/amazon-science/spot-diff)
- **Selected categories:** PCB1 and Capsules
- **Dataset archive:** [VisA_20220922.tar](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar)
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0)

The notebook downloads the official archive if it is not already present and extracts only the selected categories. Dataset images are not redistributed in this repository.

| Category | Normal | Anomaly | Total |
|---|---:|---:|---:|
| PCB1 | 1,004 | 100 | 1,104 |
| Capsules | 602 | 100 | 702 |
| **Total** | **1,606** | **200** | **1,806** |

The official test split is retained. For each seed, normal images are divided into training and validation subsets. Validation contains normal samples only and is used to set the q99 operating threshold. The `split` column in the CSV files preserves the original VisA partition label; the experimental train/validation roles are identified by the filenames.

## Repository structure

```text
Dproots-Industrial-Anomaly-Detection/
├── notebooks/
│   └── Dproots_Industrial_Anomaly_Detection_Final.ipynb
├── splits/
│   ├── train_seed_42.csv
│   ├── val_seed_42.csv
│   ├── train_seed_123.csv
│   ├── val_seed_123.csv
│   ├── train_seed_2027.csv
│   ├── val_seed_2027.csv
│   └── test_official.csv
├── results/
│   ├── baseline_results.csv
│   ├── three_seed_summary.csv
│   ├── dense_memory_results.csv
│   ├── robustness_results.csv
│   ├── defect_area_analysis.csv
│   ├── defect_area_summary.csv
│   ├── split_integrity_audit.csv
│   └── cross_split_phash_candidates.csv
├── report/
│   └── Dproots_Technical_Report.pdf
├── requirements.txt
└── README.md
```

## Method summary

The frozen DINOv2 ViT-S/14 backbone processes images resized to 518 × 518. The CLS token is excluded, leaving 1,369 spatial patch tokens of 384 dimensions. Patch features are L2-normalized.

For each category, the baseline memory bank contains 64 sampled patch vectors per normal training image and is indexed with FAISS `IndexFlatIP`. The image anomaly score is the maximum patch-level cosine distance to the nearest normal memory-bank feature. The category-specific threshold is the 99th percentile of normal validation scores and is fixed before test evaluation.

The baseline is recomputed for all three seeds (42, 123, and 2027) during a clean notebook run. The three-seed summary reports the mean and sample standard deviation. The notebook also evaluates 256-patch memory banks, brightness factors of 0.7 and 1.3, and Gaussian blur with sigma 1.0 and 2.0 while retaining the original validation-derived threshold.

## Reproducing the experiments in Google Colab

The recommended environment is **Google Colab with a GPU runtime**.

### 1. Clone this repository

Open [Google Colab](https://colab.research.google.com/), create a notebook, and run:

```python
!git clone https://github.com/sriman-06/Dproots-Industrial-Anomaly-Detection.git
%cd Dproots-Industrial-Anomaly-Detection
```

### 2. Select a GPU runtime

In Colab, select **Runtime → Change runtime type** and choose a GPU runtime, such as T4 when available.

### 3. Install dependencies

```python
!pip install -r requirements.txt
```

PyTorch and torchvision are supplied by the Colab runtime. The notebook also includes installation steps for experiment-specific packages.

### 4. Open and run the notebook

Open:

`notebooks/Dproots_Industrial_Anomaly_Detection_Final.ipynb`

Run all cells sequentially from top to bottom. The notebook downloads the VisA archive to `/content/VisA_20220922.tar` when it is not already available, extracts PCB1 and Capsules under `/content/visa_selected`, prepares the split files, and runs the feature extraction, memory-bank construction, evaluation, robustness, and failure-analysis steps.

The notebook recomputes baseline results for seeds 42, 123, and 2027. It also recomputes the dense-memory and robustness experiments across the three seeds. No previously recorded seed-42 baseline result is substituted into the current three-seed aggregation.

If you need to change dataset locations, set the `VISA_ROOT` and `VISA_ARCHIVE` environment variables before running the notebook's path-configuration cell.

### 5. Inspect exported outputs

The committed `splits/` directory contains the fixed split CSV files used for the reported run. The `results/` directory contains the exported metrics and audit tables:

- `baseline_results.csv`: six category/seed baseline records.
- `three_seed_summary.csv`: mean and sample standard deviation of baseline metrics across the three seeds.
- `dense_memory_results.csv`: results for 256 sampled patches per training image.
- `robustness_results.csv`: original, brightness, and Gaussian-blur evaluations.
- `defect_area_analysis.csv` and `defect_area_summary.csv`: per-image defect-area analysis and summary by detection outcome.
- `split_integrity_audit.csv`: train/validation/test counts and path-overlap checks.
- `cross_split_phash_candidates.csv`: perceptual-hash candidate pairs for manual near-duplicate review.

The notebook also writes split and result files to an `exports/` directory under the dataset root. Download this directory from the Colab runtime if you need a local copy of the complete run outputs.

Exact numerical results can vary with package versions, hardware, and runtime behaviour. The committed CSV files correspond to the reported experiment run.

## Technical report

The two-page report in `report/Dproots_Technical_Report.pdf` summarizes the dataset and data-integrity checks, baseline method, three-seed results, robustness and memory-density evaluations, failure analysis, deployment verdict, and a two-week improvement plan.

## Tools and disclosure

The experiments use Python, PyTorch, timm, FAISS, scikit-learn, ImageHash, scikit-image, NumPy, pandas, and Pillow. The DINOv2 backbone is pretrained and frozen; it is not fine-tuned using anomaly labels.

ChatGPT was used for coding assistance, code review, and documentation support. Dataset preparation, experiment execution, and result inspection were carried out using the notebook.

## References

- [VisA dataset and official implementation](https://github.com/amazon-science/spot-diff)
- [DINOv2](https://github.com/facebookresearch/dinov2)
- [FAISS](https://github.com/facebookresearch/faiss)
