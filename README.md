# Intel Image Classification — Customization (Project 8)

PyTorch deep-learning customization project for DSCI 619 Week 8: custom activations, custom layers, custom losses/metrics, controlled ablations, benchmarking, error analysis, and TorchScript export on the Intel Image Classification dataset.

Repository: https://github.com/acsneed/DSCI-619-Project8

## Submission status

- Pinned commit hash: `<paste output of git rev-parse HEAD after the final commit>`
- Release/tag: `v1.0-submission`
- Repo visibility: public, so no instructor collaborator access is required.

## Environment setup

- Python 3.11+ recommended.
- Create/activate an environment, then install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

- Colab/Kaggle: most dependencies are preinstalled. The notebook also tries KaggleHub if the dataset is not already present.
- Dataset layout expected by the notebook:

```text
data/seg_train/<class>/*.jpg
data/seg_test/<class>/*.jpg
```

The executed run used the Kaggle input path `/kaggle/input/datasets/puneet6060/intel-image-classification` with train/validation/test sizes **12,630 / 1,404 / 3,000**, seed **42**, batch size **64**, and **8 epochs** on a Tesla T4.

## Run commands

Interactive:

```bash
jupyter notebook Project8_Sneed_Adam.ipynb
```

Headless:

```bash
jupyter nbconvert --to notebook --execute --inplace Project8_Sneed_Adam.ipynb
```

Generated artifacts are written to `week8_intel_results/`.

## Headline results

| Model | Val Acc | Val F1 | Test Acc | Test F1 | Params | img/s |
|---|---:|---:|---:|---:|---:|---:|
| ResNet18 FineTune | 94.23% | 94.32% | 93.57% | 93.71% | 11,179,590 | 746.68 |
| ResNet18 Frozen | 90.46% | 90.63% | 89.60% | 89.77% | 3,078 | 788.16 |
| Swish Plain | 85.33% | 85.40% | 85.73% | 85.82% | 842,342 | 431.66 |
| Swish CE | 83.26% | 83.40% | 82.00% | 82.05% | 849,642 | 372.95 |
| Swish LabelSmoothing | 83.26% | 83.35% | 83.00% | 83.02% | 849,642 | 382.87 |
| Swish Focal | 83.26% | 83.29% | 82.83% | 82.78% | 849,642 | 372.09 |
| ReLU CE | 82.98% | 83.09% | 82.73% | 82.72% | 849,642 | 485.31 |
| HardSwish CE | 82.98% | 83.08% | 82.10% | 82.14% | 849,642 | 372.15 |
| Baseline CNN | 82.62% | 82.76% | 82.53% | 82.56% | 316,198 | 1446.42 |
| Augmented CNN | 82.41% | 82.58% | 82.73% | 82.77% | 316,198 | 1366.75 |

## Required ablations

Reference model: **Swish CE**. `val_f1_change_pp` is the change in validation macro-F1 versus that reference, in percentage points.

### Activation

| Model | Val F1 | Test Acc | Test F1 | Params | img/s | Δ Val F1 pp |
|---|---:|---:|---:|---:|---:|---:|
| ReLU CE | 83.09% | 82.73% | 82.72% | 849,642 | 485.31 | -0.32 |
| Swish CE | 83.40% | 82.00% | 82.05% | 849,642 | 372.95 | 0.00 |
| HardSwish CE | 83.08% | 82.10% | 82.14% | 849,642 | 372.15 | -0.32 |

### Loss

| Model | Val F1 | Test Acc | Test F1 | Params | img/s | Δ Val F1 pp |
|---|---:|---:|---:|---:|---:|---:|
| Swish CE | 83.40% | 82.00% | 82.05% | 849,642 | 372.95 | 0.00 |
| Swish LabelSmoothing | 83.35% | 83.00% | 83.02% | 849,642 | 382.87 | -0.05 |
| Swish Focal | 83.29% | 82.83% | 82.78% | 849,642 | 372.09 | -0.11 |

### Layer

| Model | Val F1 | Test Acc | Test F1 | Params | img/s | Δ Val F1 pp |
|---|---:|---:|---:|---:|---:|---:|
| Swish CE | 83.40% | 82.00% | 82.05% | 849,642 | 372.95 | 0.00 |
| Swish Plain | 85.40% | 85.73% | 85.82% | 842,342 | 431.66 | +1.99 |

Takeaway: `Swish Plain` beat the `ResidualConv + SE` reference on validation F1 and throughput, so the custom residual/SE blocks did not justify their cost in this single-seed run.

## Recommendation

The deployment candidate was selected by **validation macro-F1 before inspecting test performance**: **ResNet18 FineTune**. TorchScript export verified against eager mode; exported size was **42.838 MB** and measured CPU throughput was **35.40 images/second** in the run environment. For mobile/field devices, the smaller custom models are faster per parameter but substantially less accurate; ResNet18 FineTune is the accuracy-first choice, while quantization/pruning would be needed before treating it as mobile-ready.

## Artifacts

Running the notebook writes `week8_intel_results/` with:

- `results.csv`
- `ablation_results.csv`
- `class_counts.csv`
- `classification_report.csv`
- `top_confusion_pairs.csv`
- learning-curve PNGs
- `confusion_matrix.png`
- `representative_errors.png`
- best-model PyTorch checkpoints
- `best_model_torchscript.pt`
- `report.md`

Large checkpoints (`*.pt`, `*.pth`, `*.ckpt`) are git-ignored. Attach them to the `v1.0-submission` GitHub release or another artifact store if graders need the binary files.

## Submission checklist

- [ ] Public or private GitHub repo URL submitted.
- [ ] `v1.0-submission` tag/release created.
- [ ] Exact commit hash recorded above.
- [ ] README includes environment setup, run commands, ablation tables, and artifact locations.
- [ ] `report.md` is linked/generated under `week8_intel_results/`.
