<p align="center">
<a href="./README.md"><img src="https://img.shields.io/badge/English-EN-64748b?style=flat-square&labelColor=111827" alt="English"></a>
<a href="./README-zh.md"><img src="https://img.shields.io/badge/%E4%B8%AD%E6%96%87-CN-16a34a?style=flat-square&labelColor=111827" alt="中文"></a>
</p>

<h1 align="center">基于跨尺度耦合与 spoof 感知异常检测的单类掌纹防伪</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Pattern%20Recognition-2026-f59e0b?style=flat-square&labelColor=111827" alt="Pattern Recognition 2026">
  <a href="https://doi.org/10.1016/j.patcog.2026.115535"><img src="https://img.shields.io/badge/DOI-10.1016%2Fj.patcog.2026.115535-b91c1c?style=flat-square&labelColor=111827" alt="DOI"></a>
  <a href="https://www.sciencedirect.com/science/article/abs/pii/S0031320326024982"><img src="https://img.shields.io/badge/Paper-ScienceDirect-16a34a?style=flat-square&labelColor=111827" alt="Paper"></a>
  <a href="https://mega.nz/folder/mW5GDRbA#fM-gjGN28fZ-O8bSyFFNSw"><img src="https://img.shields.io/badge/Weights-MEGA-2563eb?style=flat-square&labelColor=111827" alt="Weights"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-64748b?style=flat-square&labelColor=111827" alt="License"></a>
</p>

<p align="center">
  <img src="assets/fig1_motivation.png" alt="二分类与单类异常检测的对比" width="85%">
</p>

&emsp;本文发表于 *Pattern Recognition*（2026）的官方实现。我们将掌纹防伪重新定义为**单类异常检测**：网络仅在真实掌纹上训练，学习物理伪造无法复现的、跨尺度一致的生理连贯性。带有双路径解码器的跨尺度编码器对这一连贯性建模；基于傅里叶的伪 spoof 合成结合随机掩码，使 spoof 感知估计器在不使用任何真实 spoof 样本的情况下定位未知攻击。

## 安装

&emsp;Python 3.10+（实验使用 Python 3.10.12、PyTorch/CUDA，单张 RTX 3060 Ti）。

```bash
pip install -r requirements.txt
```

## 数据

&emsp;使用两个数据库：**XJTU-PalmReplay**（16,000 张真实 MPD 样本，以及五个重放子集 `f1`–`f5`）与 **PrintPalm**（弯曲和展平的移动打印攻击）。图像仅通过 CSV manifest 读取。

<p align="center">
  <img src="assets/datasets.png" alt="真实样本、重放与打印攻击样本" width="85%">
</p>

&emsp;期望的图像目录结构：

```text
dataset/
├── PalmPrint/<subject_id>/{Real,Bend,Flatten}/*.jpg
└── PalmRepaly/part1 ... part5/{train,test}/<subject_id>/{real,f1,...,f5}/*.jpg
```

&emsp;Manifest 列：

```csv
image_path,id,attack_type,label
dataset/PalmPrint/015M/Real/015_F_L3.jpg,015M,real,0
dataset/PalmRepaly/part1/test/124/f1/75.jpg,PRepaly_124,screen_f1,1
```

&emsp;`label` 中 `0` 表示真实，`1` 表示 spoof；**训练用 manifest 仅包含真实样本**。若要重新生成 manifest，请修改 `scripts/make_manifest.py` 中的 `PROTOCOLS`，然后运行 `python scripts/make_manifest.py`。

### 评测协议

&emsp;所有协议都仅在真实样本上训练。P4 为零样本跨媒介设置：用于阈值调优的攻击媒介与测试时使用的不同。

| 协议 | Manifest 目录 | 验证集攻击 | 测试集攻击 |
| --- | --- | --- | --- |
| P1-Screen (all) | `manifests/P1-Screen/P1_Screen_all` | screen f1–f5 | screen f1–f5 |
| P1-Screen (f1 … f5) | `manifests/P1-Screen/P1_Screen_f1` … `f5` | 单个重放子集 | 同一子集 |
| P2-Print (all) | `manifests/P2-Print/P2_Print_all` | bend + flatten | bend + flatten |
| P2-Print (bend / flatten) | `manifests/P2-Print/P2_Print_bend` / `_flatten` | 一种打印类型 | 同一类型 |
| P3-Mixed-type | `manifests/P3-Mixed-type/P3-Mmixed-type` | print + screen | print + screen |
| P4-Cross-type (print → screen) | `manifests/P4-Cross-tyoe/P4_Print_Screen` | 仅 print | 仅 screen |
| P4-Cross-type (screen → print) | `manifests/P4-Cross-tyoe/P4_Screen_Print` | 仅 screen | 仅 print |

## 权重

&emsp;从 [MEGA](https://mega.nz/folder/mW5GDRbA#fM-gjGN28fZ-O8bSyFFNSw) 下载，并将各 `best.pt` 放到 `checkpoints/<protocol>/` 下。检查点不包含在本仓库中。每个检查点保存模型权重、单类中心及其训练配置。

## 快速开始

&emsp;在仓库根目录运行；manifest 中的图像路径均相对于该目录。

```bash
# 训练（三个阶段：PCL -> GNM -> SAL）
python scripts/train_oneclass.py \
  --config configs/default.yaml \
  --train_csv manifests/P1-Screen/P1_Screen_all/train.csv \
  --val_csv   manifests/P1-Screen/P1_Screen_all/val.csv \
  --save_dir  outputs/P1_Screen_all

# 评测（阈值取验证集上的 EER 点，再应用到测试集）
python scripts/test_anomaly.py \
  --config configs/default.yaml \
  --checkpoint checkpoints/P1_Screen/P1_Screen_all/best.pt \
  --test_csv manifests/P1-Screen/P1_Screen_all/test.csv \
  --val_csv  manifests/P1-Screen/P1_Screen_all/val.csv \
  --output_csv outputs/P1_Screen_all
```

&emsp;`--output_csv` 写出逐样本分数（`image_path`、`label`、`score`、`score_rec`、`score_cs`、`score_oc`、`score_scm`）；指标报告输出到 `run_log.txt`。

## 引用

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

## 许可

&emsp;[MIT](LICENSE)。基于 XJTU-PalmReplay 和 MPD 掌纹数据库构建。
