# Explainable Deep Learning for Medical Image Segmentation and Disease Classification

**CHC 6096 Honours Project** · BSc (Hons) Software Engineering · CDUT–Oxford Brookes College

**Student** Jay (202318020422) · **Supervisor** Dr. Collins Sey

This project studies whether a joint model can segment breast lesions and distinguish benign from malignant ultrasound findings while producing explanations that identify the lesion and reflect the model's decisions.

[Project proposal](docs/202318020422_Project_Proposal.pdf) · [Progress presentation](docs/202318020422_Progress_Presentation.pdf) · [Full XAI results](outputs/meeting_xai_analysis/) · [Fold 1 checkpoints](https://github.com/kirayamaduo/BUS_SCAF_XAI/releases/tag/v0.1.0)

## Current findings

**Exploratory Fold 1 validation, 15 December 2026.** E6 achieved higher classification ROC-AUC than E3, but its classification Grad-CAM placed less energy inside the lesion. These scratch-trained checkpoints were selected using the same validation fold. The findings do not establish independent test performance or isolate the effects of the two architectural changes.

| Model | Dice | ROC-AUC | F1 | Classification EPG | Classification CAM-IoU | Segmentation EPG | Segmentation CAM-IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E3 · Joint baseline | 0.8847 | 0.9076 | 0.7758 | 0.1617 | 0.2190 | 0.8835 | 0.6440 |
| E6 · SCAF + mask pooling | 0.8848 | 0.9243 | 0.7601 | 0.1329 | 0.1129 | 0.6218 | 0.6424 |

The [prototype evaluation](outputs/prototype_fold1/prototype_fold1_summary.json) provides Dice, ROC-AUC and F1. The [full localisation analysis](outputs/meeting_xai_analysis/summary.json) covers 376 scans from 212 patients. The original 20 scans came from one scanner and one BI-RADS category. The mean uniform-map score on the full fold was 0.0817.

![Localisation metrics and paired patient bootstrap intervals](outputs/meeting_xai_analysis/02_localisation.png)

### Faithfulness and mechanism checks

Classification Grad-CAM uses the predicted logit at the pre-gating bottleneck. Segmentation Grad-CAM uses the mean foreground logit in the predicted region at the penultimate decoder layer. The maximum-probability pixel supplies the target for empty predictions. Reference masks enter only at scoring time.

| Classification ranking | Deletion AUC ↓ | Random ↓ | Insertion AUC ↑ | Random ↑ |
| --- | ---: | ---: | ---: | ---: |
| E3 | 0.5665 | 0.6213 | 0.6580 | 0.6213 |
| E6 | 0.6553 | 0.6485 | 0.6176 | 0.6477 |

The full network runs at every perturbation step with the original target fixed. The protocol uses 20 steps, Gaussian blur with σ = 5 pixels, and three random rankings per scan. Confidence intervals use 10,000 paired patient-cluster bootstrap draws.

In the supplementary E6 analysis, post-gating insertion AUC reached 0.7112. Ranking the mask weights alone reached 0.7083. This control limits how much of the observed gain can be attributed to class-specific gradients. The pre-gating layer remains the formal comparison.

[Sampling](outputs/meeting_xai_analysis/01_sampling.png) · [Subgroups](outputs/meeting_xai_analysis/03_strata.png) · [Examples and failures](outputs/meeting_xai_analysis/04_cases.png) · [Faithfulness curves](outputs/meeting_xai_analysis/05_faithfulness.png) · [Mechanism controls](outputs/meeting_xai_analysis/06_mechanism.png)

## Model and experiments

![SCAF multi-task network](docs/figures/Figure_3_1_Model_Architecture.png)

The shared ResNet-34 encoder supports six configurations. SCAF combines spatial and channel attention at the skip connections. Mask pooling weights bottleneck features with a downsampled, differentiable foreground probability map.

| ID | Task | Skip connections | Classification pooling | Completed work |
| --- | --- | --- | --- | --- |
| E1 | Segmentation | Standard | — | Architecture check |
| E2 | Classification | — | Global average | Architecture check |
| E3 | Joint | Standard | Global average | Fold 1 prototype and XAI |
| E4 | Joint | SCAF | Global average | Architecture check |
| E5 | Joint | Standard | Mask-guided | Architecture check |
| E6 | Joint | SCAF | Mask-guided | Fold 1 prototype and XAI |

The next controlled comparison requires E4 and E5. The full five-fold training study remains pending.

## Reproduce the analysis

The recorded environment uses Windows, Python 3.10.20, PyTorch 2.11.0 with CUDA 12.6, and an RTX 4050 Laptop GPU with 6 GB VRAM. The complete inference workflow requires CUDA. Use a fresh clone for reruns because the experiment scripts write to their corresponding output directories.

### 1. Prepare the environment

Reuse an existing compatible GPU environment if available. For a fresh Python 3.10 environment, run these commands from the repository root.

```powershell
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### 2. Prepare the data

Obtain [BUS-BRA](https://doi.org/10.1002/mp.16812) and [BUSI](https://doi.org/10.1016/j.dib.2019.104863) from their providers under the applicable dataset terms. The audit expects the following layout, with paired images and binary masks. The BUSI version used here has one combined mask per benign or malignant scan, with matching filenames in both directories.

```text
data/raw/
├── BUS-BRA/BUSBRA/
│   ├── bus_data.csv
│   ├── 5-fold-cv.csv
│   ├── Images/
│   └── Masks/
└── BUSI/BUSI/
    ├── images/
    └── labels/
```

```powershell
python data/run_real_audit.py
```

This recreates the machine-specific manifests under `data/splits/`. The [reference audit](outputs/audit/dataset_audit_summary.json) counted 1,875 BUS-BRA scans from 1,064 patients with no patient overlap across the five official folds. BUSI had 629 images and 628 unique files. The identical scans `benign_433.png` and `malignant_145.png` have conflicting labels. Historical results retain the first file in sorted order. The conflict remains unresolved.

### 3. Load the selected models

Download `E3_best.pt` and `E6_best.pt` from the [private release](https://github.com/kirayamaduo/BUS_SCAF_XAI/releases/tag/v0.1.0) into `outputs/prototype_fold1/`. Compare the SHA-256 digests with [summary.json](outputs/meeting_xai_analysis/summary.json).

```powershell
Get-FileHash outputs/prototype_fold1/*_best.pt -Algorithm SHA256
python outputs/meeting_xai_analysis/fold1.py --all
```

Omit `--all` for localisation only. The analysis strictly loads both checkpoints, with no training or ImageNet download. It scores each scan at 256 × 256. The full run also benchmarks the perturbation batch size, checks scalar agreement, evaluates E6 controls and regenerates the figures.

## Repository guide

| Location | Contents |
| --- | --- |
| [configs](configs/) · [models](models/) | Experiment settings and model definitions |
| [data](data/) · [train](train/) | Audit code, preprocessing, losses and training routines |
| [eval](eval/) · [xai](xai/) | Evaluation metrics, model verification, Grad-CAM and perturbation methods |
| [Verification](outputs/verification/) · [Prototype](outputs/prototype_fold1/) | E1–E6 checks, training histories and validation metrics |
| [Per-image results](outputs/meeting_xai_analysis/localisation.csv) · [Subgroups](outputs/meeting_xai_analysis/strata.csv) | Localisation, predictions, Dice and stratified statistics |
| [Perturbations](outputs/meeting_xai_analysis/faith_summary.json) · [Diagnostics](outputs/meeting_xai_analysis/diagnostics.json) | AUC summaries, random controls and uncertainty estimates. Full curves are stored alongside them in JSONL format. |
| [docs](docs/) · [scripts](scripts/) | Proposal, editable figures, bibliography, revised progress slides and the original presentation builder |

The historical prototype used 1,499 training scans and 376 validation scans over 15 epochs. The training entry point in `train/run_busbra_prototype.py` selects initialisation from the local weight cache and sets its own learning rate. Running it can replace the selected checkpoints.

This private repository contains research materials and derived examples. Keep the raw datasets and local manifests outside Git. The models are experimental and have not been validated for clinical use.
