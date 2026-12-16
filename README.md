# One-Class Palmprint Anti-Spoofing via Cross-Scale Coupling and Spoof-Aware Anomaly Detection

![Pattern Recognition 2026](https://img.shields.io/badge/Pattern%20Recognition-2026-f59e0b?style=flat-square&labelColor=111827) [![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.patcog.2026.115535-b91c1c?style=flat-square&labelColor=111827)](https://doi.org/10.1016/j.patcog.2026.115535) [![Paper](https://img.shields.io/badge/Paper-ScienceDirect-16a34a?style=flat-square&labelColor=111827)](https://www.sciencedirect.com/science/article/abs/pii/S0031320326024982) [![Pretrained Weights](https://img.shields.io/badge/Weights-MEGA-2563eb?style=flat-square&labelColor=111827)](https://mega.nz/folder/mW5GDRbA#fM-gjGN28fZ-O8bSyFFNSw) [![License](https://img.shields.io/badge/License-MIT-64748b?style=flat-square&labelColor=111827)](LICENSE)

This repository is the official implementation of *One-class palmprint anti-spoofing via cross-scale coupling and spoof-aware anomaly detection* (Pattern Recognition, 2026).

We reformulate palmprint anti-spoofing as **one-class anomaly learning**: the network is trained exclusively on bona fide palmprints and learns the invariant cross-scale physiological coherence that physical forgeries cannot replicate. A cross-scale encoder feeds a dual-path decoder that jointly performs pixel-level spatial reconstruction and macro-to-micro structural prediction, compacting the representation into a normality hypersphere. A Fourier amplitude spectrum mixing strategy with random masking synthesizes localized pseudo-spoofs, so a spoof-aware estimator can localize manipulated regions without overfitting to any specific attack medium. At inference, anomalies are detected by measuring deviations from the established physiological consistency.

![Binary classification versus one-class anomaly detection](assets/fig1_motivation.png)

## Repository Layout

```text
.
├── ocpalm/                  # Model package
│   ├── model.py             # OCPalmNet: branches, dual-path decoder, spoof-aware head
│   ├── backbones.py         # Multi-scale encoder
│   ├── modules.py           # Macro / meso / micro branches, reliability gate, consistency head
│   ├── losses.py            # Reconstruction, cross-scale, one-class and counterfactual losses
│   ├── perturbations.py     # Fourier amplitude mixing and mask-guided pseudo-spoofs
│   ├── anomaly.py           # Anomaly scoring at inference
│   └── utils.py
├── dataset/                 # Manifest-driven dataset and transforms
├── scripts/
│   ├── make_manifest.py     # Build train / val / test CSV manifests for each protocol
│   ├── train_oneclass.py    # One-class training entrypoint
│   └── test_anomaly.py      # Evaluation and ISO/IEC 30107-3 metric report
├── configs/
│   └── default.yaml         # Every hyper-parameter lives here
├── assets/                  # Figures from the paper used by this README
├── checkpoints/             # Pretrained weights (not tracked)
├── manifests/               # Protocol CSV splits (not tracked)
├── outputs/                 # Logs, best.pt, score CSVs and figures (not tracked)
├── requirements.txt
└── LICENSE
```

## Installation

Python 3.10+ is recommended.

```bash
pip install -r requirements.txt
```

All experiments in the paper were run on a single NVIDIA GeForce RTX 3060 Ti (8 GB) with Python 3.10.12 and PyTorch on CUDA.

## Pretrained Weights

Download the pretrained weights from [MEGA](https://mega.nz/folder/mW5GDRbA#fM-gjGN28fZ-O8bSyFFNSw), then place them under `checkpoints/` following the layout below. Checkpoint files are intentionally excluded from this repository.

```text
checkpoints/
├── P1_Screen/
│   ├── P1_Screen_all/best.pt
│   ├── P1_Screen_f1/best.pt
│   ├── P1_Screen_f2/best.pt
│   ├── P1_Screen_f3/best.pt
│   ├── P1_Screen_f4/best.pt
│   └── P1_Screen_f5/best.pt
├── P2_Print/
│   ├── P2_Print_all/best.pt
│   ├── P4_Print_bend/best.pt
│   └── P4_Print_flatten/best.pt
├── P3_Mixed-type/mixed-type/best.pt
└── P4_cross-type/
    ├── P4_Print_Screen/best.pt
    └── P4_Screen_Print/best.pt
```

Each `best.pt` is the checkpoint with the lowest validation HTER of its protocol, and stores the model weights, the one-class center and the exact configuration used for training.

## Data Preparation

Two databases are used:

- **XJTU-PalmReplay** — 96,000 palmprint images: 16,000 bona fide samples from the original MPD database and 80,000 replay attacks captured under five camera / display configurations, giving five subsets `f1`–`f5` of 16,000 fake images each.
- **PrintPalm** — a print-attack database with bent and flattened printed palmprints, built to cover the scarce print-attack benchmarks.

![Bona fide, replay attack and print attack samples](assets/datasets.png)

Images are expected to be organized as follows, and are read exclusively through CSV manifests:

```text
dataset/
├── PalmPrint/
│   └── <subject_id>/
│       ├── Real/        # bona fide palmprints
│       ├── Bend/        # print attack, bent
│       └── Flatten/     # print attack, flattened
└── PalmRepaly/
    └── part1 ... part5/
        ├── train/<subject_id>/{real,f1,...,f5}/*.jpg
        └── test/<subject_id>/{real,f1,...,f5}/*.jpg
```

A manifest is a CSV file with the following columns:

```csv
image_path,id,attack_type,label
dataset/PalmPrint/015M/Real/015_F_L3.jpg,015M,real,0
dataset/PalmRepaly/part1/test/124/f1/75.jpg,PRepaly_124,screen_f1,1
```

`label` is `0` for bona fide and `1` for spoof. **Training manifests must contain bona fide images only** — that is the whole point of the one-class setting. To regenerate the manifests, edit the `PROTOCOLS` dictionary in `scripts/make_manifest.py` and run:

```bash
python scripts/make_manifest.py
```

### Evaluation Protocols

Every protocol trains on bona fide palmprints only; attacks appear in the validation and test splits.

| Protocol | Manifest directory | Val attacks | Test attacks | Train / Val / Test |
| --- | --- | --- | --- | --- |
| P1-Screen (all) | `manifests/P1-Screen/P1_Screen_all` | screen f1–f5 | screen f1–f5 | 5,412 / 4,800 / 9,449 |
| P1-Screen (f1 … f5) | `manifests/P1-Screen/P1_Screen_f1` … `f5` | one replay subset | same subset | 5,412 / 1,600 / 3,149 |
| P2-Print (all) | `manifests/P2-Print/P2_Print_all` | bend + flatten | bend + flatten | 1,800 / 826 / 1,689 |
| P2-Print (bend / flatten) | `manifests/P2-Print/P2_Print_bend` / `_flatten` | one print type | same type | 1,800 / 549 / 1,121 |
| P3-Mixed-type | `manifests/P3-Mixed-type/P3-Mmixed-type` | print + screen | print + screen | 7,149 / 4,662 / 12,693 |
| P4-Cross-type (print → screen) | `manifests/P4-Cross-tyoe/P4_Print_Screen` | print only | screen only | 2,092 / 1,579 / 46,716 |
| P4-Cross-type (screen → print) | `manifests/P4-Cross-tyoe/P4_Screen_Print` | screen only | print only | 6,212 / 8,969 / 7,938 |

P4 is the zero-shot cross-media setting: the attack medium used to tune the threshold is never the one used at test time.

## Quick Start

Run all commands from the repository root — image paths inside the manifests are relative to it.

### 1. Train

```bash
python scripts/train_oneclass.py \
  --config configs/default.yaml \
  --train_csv manifests/P1-Screen/P1_Screen_all/train.csv \
  --val_csv   manifests/P1-Screen/P1_Screen_all/val.csv \
  --save_dir  outputs/P1_Screen_all
```

- `--config`: YAML configuration holding every hyper-parameter
- `--train_csv`: bona fide-only training manifest
- `--val_csv`: validation manifest (bona fide + spoof), used to select `best.pt` by lowest HTER
- `--save_dir`: where `best.pt`, `last.pt` and the run log are written; defaults to `outputs/<run_name>`

Training runs in three stages: reconstruction warm-up (stage 1), one-class center compaction (stage 2) and pseudo-spoof boundary repulsion (stage 3). The stage schedule is controlled by `configs/default.yaml`.

### 2. Evaluate

```bash
python scripts/test_anomaly.py \
  --config configs/default.yaml \
  --checkpoint checkpoints/P1_Screen/P1_Screen_all/best.pt \
  --test_csv manifests/P1-Screen/P1_Screen_all/test.csv \
  --val_csv  manifests/P1-Screen/P1_Screen_all/val.csv \
  --output_csv outputs/P1_Screen_all
```

The decision threshold is fixed at the EER operating point of the validation set and then applied to the test set, following ISO/IEC 30107-3. The script reports AUC, EER, APCER, BPCER, HTER and TPR@FPR=1% / 5%, and appends the report to `run_log.txt` in the output directory.

- `--checkpoint`: weights to evaluate; defaults to `outputs/<run_name>/best.pt`
- `--test_csv` / `--val_csv`: manifests to score; the validation set only fixes the EER threshold
- `--output_csv`: where the per-sample scores are written. Pass a directory to get `test_scores.csv` inside it, or a `.csv` path to name the file yourself. Each row holds `image_path`, `label` and the four score components (`score`, `score_rec`, `score_cs`, `score_oc`, `score_scm`).

## Configuration

All hyper-parameters, dataset paths and model settings live in `configs/default.yaml`; nothing is hard-coded in the training or evaluation scripts. The random seed is fixed to **2026** throughout the codebase for reproducibility.

The anomaly score is a weighted sum of four terms, configured under `score:`:

```text
score = alpha_rec * reconstruction error
      + beta_cs   * cross-scale inconsistency
      + gamma_oc  * distance to the one-class center
      + delta_scm * spoof cue map response
```

## Results

Per-protocol comparisons against state-of-the-art one-class anti-spoofing methods are reported in the paper. Run the evaluation command above to reproduce the numbers for any protocol with the released checkpoints.

<!--
Fill in the table below from the paper, then remove this comment.

| Protocol | AUC (%) | EER (%) | APCER (%) | BPCER (%) | HTER (%) |
| --- | --- | --- | --- | --- | --- |
| P1-Screen (all) | | | | | |
| P2-Print (all) | | | | | |
| P3-Mixed-type | | | | | |
| P4 print -> screen | | | | | |
| P4 screen -> print | | | | | |
-->

## Acknowledgements

This repository builds on the XJTU-PalmReplay and MPD palmprint databases, and on the broader line of work on one-class anomaly detection for biometric presentation attack detection. We thank the authors of these resources for making them available to the community.

## Citation

If you find this project useful, please cite:

```bibtex
@article{xu2026oneclass,
  title   = {One-class palmprint anti-spoofing via cross-scale coupling and spoof-aware anomaly detection},
  author  = {Xu, Huantian and Wong, Wai Keung and Fei, Lunke and Zhao, Shuping and Zhu, Jian and Jia, Wei},
  journal = {Pattern Recognition},
  pages   = {115535},
  year    = {2026},
  doi     = {10.1016/j.patcog.2026.115535}
}
```

## License

This project is released under the [MIT License](LICENSE).
