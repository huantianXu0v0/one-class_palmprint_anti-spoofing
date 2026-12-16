<h1 align="center">One-Class Palmprint Anti-Spoofing via Cross-Scale Coupling and Spoof-Aware Anomaly Detection</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Pattern%20Recognition-2026-f59e0b?style=flat-square&labelColor=111827" alt="Pattern Recognition 2026">
  <a href="https://doi.org/10.1016/j.patcog.2026.115535"><img src="https://img.shields.io/badge/DOI-10.1016%2Fj.patcog.2026.115535-b91c1c?style=flat-square&labelColor=111827" alt="DOI"></a>
  <a href="https://www.sciencedirect.com/science/article/abs/pii/S0031320326024982"><img src="https://img.shields.io/badge/Paper-ScienceDirect-16a34a?style=flat-square&labelColor=111827" alt="Paper"></a>
  <a href="https://mega.nz/folder/mW5GDRbA#fM-gjGN28fZ-O8bSyFFNSw"><img src="https://img.shields.io/badge/Weights-MEGA-2563eb?style=flat-square&labelColor=111827" alt="Weights"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-64748b?style=flat-square&labelColor=111827" alt="License"></a>
</p>

<p align="center">
  <img src="assets/fig1_motivation.png" alt="Binary classification versus one-class anomaly detection" width="85%">
</p>

&emsp;Official implementation of our paper published in *Pattern Recognition* (2026).

## Install

&emsp;Python 3.10+ (experiments were run with Python 3.10.12, PyTorch/CUDA, one RTX 3060 Ti).

```bash
pip install -r requirements.txt
```

## Data

&emsp;Two databases are used: **XJTU-PalmReplay** (16,000 bona fide MPD samples plus five replay subsets `f1`–`f5`) and **PrintPalm** (bent and flattened print attacks). Images are read only through CSV manifests.

<p align="center">
  <img src="assets/datasets.png" alt="Bona fide, replay and print attack samples" width="85%">
</p>

&emsp;Expected image layout:

```text
dataset/
├── PalmPrint/<subject_id>/{Real,Bend,Flatten}/*.jpg
└── PalmRepaly/part1 ... part5/{train,test}/<subject_id>/{real,f1,...,f5}/*.jpg
```

&emsp;Manifest columns:

```csv
image_path,id,attack_type,label
dataset/PalmPrint/015M/Real/015_F_L3.jpg,015M,real,0
dataset/PalmRepaly/part1/test/124/f1/75.jpg,PRepaly_124,screen_f1,1
```

&emsp;`label` is `0` for bona fide and `1` for spoof; **training manifests contain bona fide samples only**. To rebuild the manifests, edit `PROTOCOLS` in `scripts/make_manifest.py` and run `python scripts/make_manifest.py`.

### Evaluation protocols

&emsp;All protocols train on bona fide samples only. P4 is the zero-shot cross-media setting: the attack medium used for threshold tuning differs from the one used at test time.

| Protocol | Manifest directory | Val attacks | Test attacks |
| --- | --- | --- | --- |
| P1-Screen (all) | `manifests/P1-Screen/P1_Screen_all` | screen f1–f5 | screen f1–f5 |
| P1-Screen (f1 … f5) | `manifests/P1-Screen/P1_Screen_f1` … `f5` | one replay subset | same subset |
| P2-Print (all) | `manifests/P2-Print/P2_Print_all` | bend + flatten | bend + flatten |
| P2-Print (bend / flatten) | `manifests/P2-Print/P2_Print_bend` / `_flatten` | one print type | same type |
| P3-Mixed-type | `manifests/P3-Mixed-type/P3-Mmixed-type` | print + screen | print + screen |
| P4-Cross-type (print → screen) | `manifests/P4-Cross-tyoe/P4_Print_Screen` | print only | screen only |
| P4-Cross-type (screen → print) | `manifests/P4-Cross-tyoe/P4_Screen_Print` | screen only | print only |

## Weights

&emsp;Download from [MEGA](https://mega.nz/folder/mW5GDRbA#fM-gjGN28fZ-O8bSyFFNSw) and place each `best.pt` under `checkpoints/<protocol>/`. Checkpoints are excluded from this repository. Each checkpoint stores the model weights, the one-class center and its training configuration.

## Quick Start

&emsp;Run from the repository root; manifest image paths are relative to it.

```bash
# Train (three stages: reconstruction warm-up, one-class compaction, pseudo-spoof repulsion)
python scripts/train_oneclass.py \
  --config configs/default.yaml \
  --train_csv manifests/P1-Screen/P1_Screen_all/train.csv \
  --val_csv   manifests/P1-Screen/P1_Screen_all/val.csv \
  --save_dir  outputs/P1_Screen_all

# Evaluate (threshold = EER point on validation, then applied to test)
python scripts/test_anomaly.py \
  --config configs/default.yaml \
  --checkpoint checkpoints/P1_Screen/P1_Screen_all/best.pt \
  --test_csv manifests/P1-Screen/P1_Screen_all/test.csv \
  --val_csv  manifests/P1-Screen/P1_Screen_all/val.csv \
  --output_csv outputs/P1_Screen_all
```

&emsp;`--output_csv` writes per-sample scores (`image_path`, `label`, `score`, `score_rec`, `score_cs`, `score_oc`, `score_scm`); the metric report goes to `run_log.txt`.

## Losses and scores

&emsp;Terminology follows Sec. 3.4 and 3.5 of the paper. All hyper-parameters are in `configs/default.yaml` (seed fixed to 2026).

| Paper term (Sec. 3.4) | Code | Config weight |
| --- | --- | --- |
| Masked reconstruction loss | `masked_reconstruction_loss()` in `ocpalm/losses.py` | `lambda_rec`, `lambda_grad` |
| Cross-scale structural consistency loss | `cross_scale_consistency_loss()` | `lambda_cs` |
| Gate regularization loss | `gate_border_regularizer()` | `lambda_gate` |
| One-class normality loss (compactness) | `OneClassCenterLoss` | `lambda_oc` |
| Variance preservation term | `variance_regularizer()` | `lambda_var` |
| Augmentation consistency loss | `embedding_consistency_loss()` | `lambda_aug` |
| Spoof cue map supervision loss | `binary_cross_entropy_with_logits(scm_logits, scm_gt)` in `scripts/train_oneclass.py` | `lambda_cf` |
| Residual-consistency loss | symmetric MSE between `error_map` and `scm_pred` in `scripts/train_oneclass.py` | `lambda_cf` |

| Paper term (Sec. 3.5) | Score field | Config weight |
| --- | --- | --- |
| Reconstruction score | `score_rec` in `ocpalm/anomaly.py` | `alpha_rec` |
| Cross-scale prediction score | `score_cs` | `beta_cs` |
| Normality score | `score_oc` | `gamma_oc` |
| Spoof cue score | `score_scm` | `delta_scm` |

&emsp;The final anomaly score is the weighted sum of the four scores. Report metrics: AUC, EER, APCER, BPCER, ACER and TPR@FPR=1% / 5% (ISO/IEC 30107-3). Full comparisons are in the paper.

## Citation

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

&emsp;[MIT](LICENSE). Built on the XJTU-PalmReplay and MPD palmprint databases.
