# Industrial Anomaly Detection on VisA

A normal-only anomaly-detection study on two VisA product categories: **PCB1** and **Capsules**. The project evaluates a frozen DINOv2 feature extractor with a patch-level nearest-neighbour memory bank, including three-seed evaluation, image-level operating thresholds, brightness and blur perturbations, and a denser-memory experiment.

> **Assessment status:** experimental prototype. The current operating point has high defect miss rates and is **not suitable for autonomous factory-line rejection**. At most, it could be evaluated as a secondary screening aid with human inspection retained.

## Dataset

- **Source:** [Amazon Science VisA / Spot-the-Difference](https://github.com/amazon-science/spot-diff)
- **Dataset licence:** CC BY 4.0 (see the dataset source for the licence and attribution requirements).
- Only the PCB1 and Capsules categories are used. Images are not redistributed in this repository; obtain them from the official source.

| Category | Normal images | Anomalous images | Total |
|---|---:|---:|---:|
| PCB1 | 1,004 | 100 | 1,104 |
| Capsules | 602 | 100 | 702 |
| **Total** | **1,606** | **200** | **1,806** |

The official test split is retained. The official normal training images are split into training and validation subsets using three fixed random seeds (42, 123, 2027). Validation and training contain normal images only.

| Subset | PCB1 | Capsules | Total |
|---|---:|---:|---:|
| Train normal | 768 | 461 | 1,229 |
| Validation normal | 136 | 81 | 217 |
| Test normal | 100 | 60 | 160 |
| Test anomaly | 100 | 100 | 200 |

The test set is unchanged across seeds. Train, validation, and test path-overlap checks returned zero overlaps for each seed.

## Data integrity checks

- SHA-256 comparison found **zero exact duplicate image groups** among the 1,806 images.
- Perceptual-hash screening generated candidate pairs across split boundaries. The candidate pairs were manually sampled for follow-up; 12 selected pairs were checked with SSIM. Their mean SSIM was 0.324 and maximum was 0.416.
- These checks do not establish physical-sample identity or prove the absence of all near-duplicate leakage. Repeated PCB layouts can produce perceptual-hash matches even when images are not the same capture.

## Method

1. Load a pretrained **DINOv2 ViT-S/14** model using `timm` (`vit_small_patch14_dinov2.lvd142m`) and freeze all model parameters.
2. Resize images to 518 × 518 and apply ImageNet normalization.
3. Extract 1,369 patch tokens per image, each with 384 dimensions. The CLS token is excluded.
4. L2-normalize patch features. For each normal training image, randomly sample 64 patch vectors to construct a category-specific memory bank.
5. Build a FAISS `IndexFlatIP` index for each category. The image anomaly score is the maximum patch-wise nearest-neighbour cosine distance, computed as (1 - \text{maximum cosine similarity}).
6. Set each category's decision threshold to the 99th percentile of its normal validation scores. The threshold is estimated from validation data and then held fixed for test and perturbation evaluation.

A second experiment increases memory sampling to 256 patches per training image. It uses the same feature extractor and evaluation protocol.

## Metrics

- **AUROC:** image-level ranking performance over normal and anomalous test images.
- **Defect miss rate:** false negatives divided by all anomalous test images.
- **Good-part false rejection rate:** false positives divided by all normal test images.

AUROC measures ranking, while miss and false-rejection rates depend on the selected validation threshold. They should not be interpreted interchangeably.

## Results: 64-patch baseline

Mean and standard deviation across seeds 42, 123, and 2027:

| Category | AUROC | Defect miss rate | Good-part false rejection |
|---|---:|---:|---:|
| PCB1 | 0.9148 ± 0.0074 | 0.6267 ± 0.1069 | 0.0000 ± 0.0000 |
| Capsules | 0.9738 ± 0.0061 | 0.4700 ± 0.2718 | 0.0056 ± 0.0096 |

The model ranks many anomalous images above normal images, but the q99 operating threshold misses a substantial fraction of defects. This gap between AUROC and thresholded miss rate is a central limitation of the baseline.

## Brightness and blur evaluation

The original validation-derived thresholds were kept fixed. Perturbations were applied to test images before the normal image preprocessing:

- Brightness factors: 0.7 and 1.3
- Gaussian blur: sigma 1.0 and 2.0

Mean results across the three seeds:

| Category | Condition | AUROC | Defect miss rate | Good-part false rejection |
|---|---|---:|---:|---:|
| PCB1 | Original | 0.9148 | 0.6267 | 0.0000 |
| PCB1 | Brightness 0.7 | 0.9167 | 0.6367 | 0.0000 |
| PCB1 | Brightness 1.3 | 0.8997 | 0.6367 | 0.0033 |
| PCB1 | Gaussian blur 1.0 | 0.9019 | 0.6333 | 0.0000 |
| PCB1 | Gaussian blur 2.0 | 0.8947 | 0.6633 | 0.0033 |
| Capsules | Original | 0.9738 | 0.4700 | 0.0056 |
| Capsules | Brightness 0.7 | 0.9745 | 0.4633 | 0.0056 |
| Capsules | Brightness 1.3 | 0.9527 | 0.5067 | 0.0111 |
| Capsules | Gaussian blur 1.0 | 0.9738 | 0.4667 | 0.0111 |
| Capsules | Gaussian blur 2.0 | 0.9631 | 0.4900 | 0.0111 |

Stronger blur reduced AUROC for both categories, with a larger decrease for PCB1. Increased brightness also reduced AUROC, particularly for Capsules. The miss rate remains high even before perturbation.

## Denser memory experiment: 256 patches per training image

| Category | Memory | Mean AUROC | Mean defect miss rate | Mean false rejection |
|---|---:|---:|---:|---:|
| PCB1 | 64 patches/image | 0.9148 | 0.6267 | 0.0000 |
| PCB1 | 256 patches/image | 0.9393 | 0.5767 | 0.0067 |
| Capsules | 64 patches/image | 0.9738 | 0.4700 | 0.0056 |
| Capsules | 256 patches/image | 0.9822 | 0.4700 | 0.0056 |

The 256-patch memory improves mean AUROC for both categories. PCB1's mean miss rate decreases by five percentage points, while Capsules' mean miss rate is unchanged. The memory-bank storage increases by approximately four times: from about 57.6 MB total to 230.4 MB total for the two categories. Seed variability remains, so the denser bank is a useful comparison rather than a complete solution.

## Failure analysis

For the seed-42 baseline, the selected q99 thresholds produced 142 false negatives among 200 anomalous test images and zero false positives among 160 normal images.

Five low-scoring false negatives were inspected against their ground-truth masks:

| Category / image | Anomaly score | Threshold | Mask area |
|---|---:|---:|---:|
| PCB1 / 057.JPG | 0.124422 | 0.313862 | 0.2378% |
| PCB1 / 076.JPG | 0.136882 | 0.313862 | 0.1068% |
| PCB1 / 047.JPG | 0.144102 | 0.313862 | 0.1843% |
| Capsules / 034.JPG | 0.141470 | 0.378172 | 0.0112% |
| Capsules / 037.JPG | 0.152190 | 0.378172 | 0.0129% |

The inspected PCB1 masks cover narrow, localized regions, while the two Capsules masks cover very small defect regions. Across the test anomalies, missed Capsules defects had a lower median mask area than detected Capsules defects. This is a descriptive association; it does not establish that defect area alone caused the misses.

## Factory-line assessment

**Do not use this model for autonomous accept/reject decisions.** The baseline misses too many defects at the selected operating thresholds. A low false-rejection rate does not compensate for the defect miss rate in a quality-control setting.

A limited operator-assistance trial could be considered only after additional validation on production-representative data, with human inspection retained and a defined escalation policy.

## Proposed two-week follow-up

1. **Days 1–2:** Break down false negatives by defect type, mask area, and spatial location.
2. **Days 3–5:** Compare denser patch sampling and full patch-memory coverage.
3. **Days 6–8:** Evaluate multi-scale features and alternative patch-score aggregation.
4. **Days 9–10:** Calibrate thresholds against explicit miss-versus-false-rejection costs using validation data only.
5. **Days 11–12:** Repeat three-seed and brightness/blur evaluations for shortlisted variants.
6. **Days 13–14:** Measure end-to-end latency and memory use, then run a factory-line simulation with human review.

## Reproducibility

The experiment is currently organized in a Colab notebook. Run the notebook from top to bottom in a GPU runtime after obtaining the VisA dataset from its official source. The notebook contains dataset preparation, split generation, duplicate checks, feature extraction, memory-bank construction, evaluation, perturbation tests, and failure analysis.

The fixed split CSVs used by the experiments are:

- `train_seed_42.csv`, `val_seed_42.csv`
- `train_seed_123.csv`, `val_seed_123.csv`
- `train_seed_2027.csv`, `val_seed_2027.csv`
- `test_official.csv`

Dataset images and pretrained model weights are not included in this repository. Exact package-version pinning and a standalone command-line runner remain to be added.

## Tools and AI-use disclosure

Experiments were run in Google Colab with a Tesla T4 GPU, using PyTorch, `timm`, and FAISS. The pretrained DINOv2 backbone was frozen; no supervised anomaly labels were used to train the feature extractor. ChatGPT was used for planning, code-review assistance, and documentation support. Dataset preparation, experiment execution, and result inspection were performed in the notebook.

## References

- [VisA dataset and official implementation](https://github.com/amazon-science/spot-diff)
- [DINOv2](https://github.com/facebookresearch/dinov2)
- [FAISS](https://github.com/facebookresearch/faiss)
