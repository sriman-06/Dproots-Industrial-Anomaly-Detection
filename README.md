# Industrial Anomaly Detection on VisA

A normal-only industrial anomaly detection study using the **PCB1** and **Capsules** categories from the VisA dataset. The project uses a frozen DINOv2 feature extractor and a patch-level nearest-neighbour memory bank to identify anomalous images.

The experiments were developed and executed in **Google Colab with a GPU runtime**. The repository provides the executed notebook, split definitions, result files, and a technical report.

> **Scope:** This repository is an experimental evaluation, not a production-ready inspection system. The observed defect miss rates are too high for autonomous accept/reject decisions. Human inspection must be retained.

## Project overview

The pipeline follows these steps:

1. Acquire the VisA dataset and extract the PCB1 and Capsules categories.
2. Audit image counts, annotations, and dataset paths.
3. Retain the official test split and create normal-only training and validation splits using seeds 42, 123, and 2027.
4. Extract patch-level features using a frozen DINOv2 ViT-S/14 model (timm model: vit_small_patch14_dinov2.lvd142m).
5. Build category-specific FAISS nearest-neighbour memory banks from normal training images.
6. Calculate image-level anomaly scores and select operating thresholds from normal validation data.
7. Evaluate the baseline, denser memory banks, brightness and blur perturbations, and false-negative cases.

For the full methodology, quantitative results, failure analysis, limitations, and conclusions, see the technical report in the report/ directory.

## Dataset

- **Dataset:** VisA (Visual Anomaly)
- **Official source:** [Amazon Science Spot-the-Difference / VisA](https://github.com/amazon-science/spot-diff)
- **Selected categories:** PCB1 and Capsules
- **Dataset archive:** [VisA_20220922.tar](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar)

The notebook downloads the official archive if it is not already present. It extracts only the selected categories. Dataset images are not redistributed in this repository.

| Category | Normal | Anomaly | Total |
|---|---:|---:|---:|
| PCB1 | 1,004 | 100 | 1,104 |
| Capsules | 602 | 100 | 702 |
| **Total** | **1,606** | **200** | **1,806** |

The official test split is retained. Normal training images are divided into training and validation subsets using the three fixed seeds. The split CSV files are provided under splits/. The `split` column preserves the original VisA partition label; the experimental training and validation assignments are identified by the respective CSV filenames.

## Repository structure

```text
Dproots-Industrial-Anomaly-Detection/
├── notebooks/
│   └── Dproots_Industrial_Anomaly_Detection.ipynb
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
│   ├── baseline_summary.csv
│   ├── dense_memory_results.csv
│   ├── robustness_results.csv
│   ├── defect_area_analysis.csv
│   └── split_integrity_audit.csv
├── report/
│   └── Dproots_Technical_Report.pdf
├── requirements.txt
└── README.md
```

## Reproducing the experiments in Google Colab

The recommended environment is **Google Colab with a GPU runtime**. The notebook contains the complete experiment workflow, including dataset acquisition and extraction.

### 1. Open Google Colab

Go to [Google Colab](https://colab.research.google.com/) and create a new notebook.

### 2. Clone this repository

Run the following in a Colab code cell:

```python
!git clone https://github.com/sriman-06/Dproots-Industrial-Anomaly-Detection.git
%cd Dproots-Industrial-Anomaly-Detection
```

### 3. Select a GPU runtime

In Colab, select **Runtime → Change runtime type → T4 GPU** (or another available GPU).

### 4. Install dependencies

```python
!pip install -r requirements.txt
```

PyTorch and torchvision are supplied by the Colab runtime. The notebook also contains a dependency-installation cell for the experiment packages.

### 5. Open and run the experiment notebook

Open:

notebooks/Dproots_Industrial_Anomaly_Detection.ipynb

Run the cells sequentially from the beginning. The notebook downloads the VisA archive to /content/VisA_20220922.tar when it is not already available, extracts PCB1 and Capsules under /content/visa_selected, and proceeds through data inspection, split preparation, feature extraction, memory-bank construction, evaluation, robustness testing, and failure analysis.

If you need to change the dataset locations, set the VISA_ROOT and VISA_ARCHIVE environment variables before running the notebook's path-configuration cell.

### 6. Inspect outputs

The committed split definitions are in splits/, and the experiment result CSV files are in results/. Running the notebook recomputes the experiments for seeds 123 and 2027. The recorded seed-42 baseline results are included in the three-seed aggregation; seed 42 is not independently rerun as part of that aggregation. The committed files are provided for inspection and comparison.

**Reproduction note:** Exact numerical results may vary with package versions, hardware, and runtime behaviour. The notebook records the experiment configuration and outputs used for this submission.

## Technical report

The accompanying report contains:

- Dataset and experimental setup
- Model and memory-bank methodology
- Baseline and multi-seed evaluation
- Memory-density comparison
- Brightness and blur robustness evaluation
- False-negative analysis
- Data-integrity checks, limitations, and conclusion

## Tools and disclosure

The experiments use Python, PyTorch, timm, FAISS, scikit-learn, ImageHash, scikit-image, NumPy, and pandas. The DINOv2 backbone is pretrained and frozen; it is not fine-tuned using anomaly labels.

ChatGPT was used for coding assistance, code review, and documentation support. Dataset preparation, experiment execution, and result inspection were carried out using the notebook.

## References

- [VisA dataset and official implementation](https://github.com/amazon-science/spot-diff)
- [DINOv2](https://github.com/facebookresearch/dinov2)
- [FAISS](https://github.com/facebookresearch/faiss)
