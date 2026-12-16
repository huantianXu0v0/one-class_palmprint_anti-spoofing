from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ocpalm import build_model_from_config
from ocpalm.anomaly import anomaly_score
from ocpalm.losses import make_patch_mask
from ocpalm.utils import ensure_dir, load_yaml
from dataset.palm_dataset import PalmManifestDataset
from dataset.transforms import build_test_transforms


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate spoof-aware anomaly scores.")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "default.yaml"))
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--test_csv", type=str, default=None)
    parser.add_argument("--val_csv", type=str, default=None)
    parser.add_argument("--output_csv", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_yaml(args.config)
    run_name = cfg.get("run_name", "default_run")

    if args.checkpoint is not None:
        cfg["test"]["checkpoint"] = args.checkpoint
    else:

        cfg["test"]["checkpoint"] = str(PROJECT_ROOT / "outputs" / run_name / "best.pt")

    if args.test_csv is not None:
        cfg["data"]["test_csv"] = args.test_csv

    if args.val_csv is not None:
        cfg["data"]["val_csv"] = args.val_csv

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = PROJECT_ROOT / cfg["test"]["checkpoint"] if not Path(cfg["test"]["checkpoint"]).is_absolute() else Path(cfg["test"]["checkpoint"])

    if args.output_csv is not None:
        if args.output_csv.endswith('.csv'):
            cfg["test"]["output_csv"] = args.output_csv
        else:
            cfg["test"]["output_csv"] = str(Path(args.output_csv) / "test_scores.csv")
    else:

        cfg["test"]["output_csv"] = str(ckpt_path.parent / "test_scores.csv")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if "cfg" in ckpt:
        saved_cfg = ckpt["cfg"]
        saved_cfg["data"]["test_csv"] = cfg["data"]["test_csv"]
        if "val_csv" in cfg["data"]:
            saved_cfg["data"]["val_csv"] = cfg["data"]["val_csv"]
        saved_cfg["test"] = cfg["test"]
        cfg = saved_cfg

    model = build_model_from_config(cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    center = ckpt["center"].to(device)

    image_size = int(cfg["data"]["image_size"])
    tfm = build_test_transforms(image_size, bool(cfg["data"].get("use_grayscale", False)))
    test_csv = PROJECT_ROOT / cfg["data"]["test_csv"] if not Path(cfg["data"]["test_csv"]).is_absolute() else Path(cfg["data"]["test_csv"])

    def evaluate_manifest(csv_path, desc):
        ds = PalmManifestDataset(
            str(csv_path), transform=tfm, path_column=cfg["data"].get("path_column", "image_path"),
            label_column=cfg["data"].get("label_column", "label"), train_mode=False,
        )
        loader = DataLoader(ds, batch_size=int(cfg["test"].get("batch_size", 32)),
                            shuffle=False, num_workers=int(cfg["data"].get("num_workers", 4)), pin_memory=True)
        rows = []
        with torch.no_grad():
            for batch in tqdm(loader, desc=desc):
                x = batch["image"].to(device, non_blocking=True)
                mask = make_patch_mask(x.shape[0], x.shape[-2], x.shape[-1], int(cfg["mask"].get("patch_size", 16)), float(cfg["mask"].get("mask_ratio", 0.35)), device)
                out = model(x, mask=mask)
                score_dict = anomaly_score(out, x, mask, center, cfg.get("score", {}))
                for i, path in enumerate(batch["path"]):
                    rows.append({"image_path": path, "label": int(batch["label"][i].item()),
                        "score": float(score_dict["score"][i].cpu()), "score_rec": float(score_dict["score_rec"][i].cpu()),
                        "score_cs": float(score_dict["score_cs"][i].cpu()), "score_oc": float(score_dict["score_oc"][i].cpu()),"score_scm":float(score_dict["score_scm"][i].cpu())})
        return pd.DataFrame(rows)

    if "val_csv" in cfg["data"] and cfg["data"]["val_csv"]:
        val_csv_cfg = cfg["data"]["val_csv"]
        val_csv = PROJECT_ROOT / val_csv_cfg if not Path(val_csv_cfg).is_absolute() else Path(val_csv_cfg)
    else:
        val_csv = test_csv.parent / "val.csv"

    if val_csv.exists():
        df_val = evaluate_manifest(val_csv, "testing val")
    else:
        df_val = None

    df = evaluate_manifest(test_csv, "testing test")

    out_csv = PROJECT_ROOT / cfg["test"]["output_csv"] if not Path(cfg["test"]["output_csv"]).is_absolute() else Path(cfg["test"]["output_csv"])
    ensure_dir(out_csv.parent)
    df.to_csv(out_csv, index=False)
    print(f"Saved scores to: {out_csv}")

    valid = df[df["label"] >= 0]
    if valid["label"].nunique() == 2:
        try:
            from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
            import numpy as np
            import datetime

            y_true = valid["label"].values
            y_score = valid["score"].values

            auc = roc_auc_score(y_true, y_score)
            ap = average_precision_score(y_true, y_score)
            fpr, tpr, thresholds = roc_curve(y_true, y_score)

            if df_val is not None:
                val_valid = df_val[df_val["label"] >= 0]
                y_val_true = val_valid["label"].values
                y_val_score = val_valid["score"].values
                fpr_v, tpr_v, thresholds_v = roc_curve(y_val_true, y_val_score)
                fnr_v = 1 - tpr_v
                eer_index_v = np.nanargmin(np.absolute((fnr_v - fpr_v)))
                eer_threshold = thresholds_v[eer_index_v]
            else:
                fnr = 1 - tpr
                eer_index = np.nanargmin(np.absolute((fnr - fpr)))
                eer_threshold = thresholds[eer_index]

            y_pred = (y_score > eer_threshold).astype(int)
            spoof_mask = (y_true == 1)
            real_mask = (y_true == 0)

            apcer = np.sum((y_pred == 0) & spoof_mask) / np.sum(spoof_mask) if np.sum(spoof_mask) > 0 else 0.0
            bpcer = np.sum((y_pred == 1) & real_mask) / np.sum(real_mask) if np.sum(real_mask) > 0 else 0.0
            hter = (apcer + bpcer) / 2

            fnr = 1 - tpr
            eer_index = np.nanargmin(np.absolute((fnr - fpr)))
            eer = fpr[eer_index]

            fpr_target_1 = 0.01
            idx_fpr1 = np.where(fpr <= fpr_target_1)[0][-1] if len(np.where(fpr <= fpr_target_1)[0]) > 0 else 0
            tpr_at_fpr1 = tpr[idx_fpr1]

            fpr_target_5 = 0.05
            idx_fpr5 = np.where(fpr <= fpr_target_5)[0][-1] if len(np.where(fpr <= fpr_target_5)[0]) > 0 else 0
            tpr_at_fpr5 = tpr[idx_fpr5]

            report = (
                "\n==================================================\n"
                f"=== Face/Palm Anti-Spoofing Academic Metrics ===\n"
                f"Test Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                f"Checkpoint: {ckpt_path}\n"
                f"Test Set: {test_csv}\n"
                f"--------------------------------------------------\n"
                f"1. AUC (Area Under Curve)    = {auc * 100:.2f}%\n"
                f"2. EER (Equal Error Rate)    = {eer * 100:.2f}%\n"
                f"   -> 截断阈值 (Threshold)    = {eer_threshold:.4f}\n"
                f"--- 经典学界指标 & ISO/IEC 30107-3 ---\n"
                f"3. FAR / APCER (攻击被放行率) = {apcer * 100:.2f}%\n"
                f"4. FRR / BPCER (活体被拒绝率) = {bpcer * 100:.2f}%\n"
                f"5. HTER (半总错误率)          = {hter * 100:.2f}%\n"
                f"--- 严格防伪场景测试 (TAR@FAR) ---\n"
                f"6. TPR @ FPR=1%  (TAR@FAR=1%) = {tpr_at_fpr1 * 100:.2f}%\n"
                f"7. TPR @ FPR=5%  (TAR@FAR=5%) = {tpr_at_fpr5 * 100:.2f}%\n"
                "==================================================\n"
            )

            print(report)

            log_file_path = out_csv.parent / "run_log.txt"
            with open(log_file_path, "a", encoding="utf-8") as f:
                f.write(report)

        except Exception as exc:
            print(f"Metrics skipped: {exc}")
    else:

        avg_score = valid["score"].mean()
        print(f"\n[检测到单类数据] 测试集中只有 {valid['label'].nunique()} 种标签。")
        print(f"无法计算 AUC / EER（需要活体和假体同时存在）。")
        print(f"当前所有样本的平均异常得分 (Anomaly Score) 为: {avg_score:.4f}\n")

if __name__ == "__main__":
    main()
