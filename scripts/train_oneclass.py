from __future__ import annotations

import argparse
import sys
import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score
import math
import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

STAGE_NAMES = {1: "PCL", 2: "GNM", 3: "SAL"}

from ocpalm import build_model_from_config
from ocpalm.anomaly import anomaly_score
from ocpalm.losses import (
    OneClassCenterLoss,
    cross_scale_consistency_loss,
    embedding_consistency_loss,
    gate_border_regularizer,
    make_patch_mask,
    masked_reconstruction_loss,
    variance_regularizer,
)
from ocpalm.perturbations import mask_guided_pseudo_spoof
from ocpalm.utils import ensure_dir, load_yaml, save_yaml, set_seed
from dataset.palm_dataset import PalmManifestDataset
from dataset.transforms import build_train_transforms, build_test_transforms


def parse_args():
    parser = argparse.ArgumentParser(description="Train the one-class palmprint anti-spoofing network with bona fide palms only.")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "default.yaml"))
    parser.add_argument("--train_csv", type=str, default=None)
    parser.add_argument("--val_csv", type=str, default=None, help="Validation CSV (real + spoof) to save best.pt by lowest HTER.")
    parser.add_argument("--save_dir", type=str, default=None, help="Where to write best.pt / last.pt. Defaults to outputs/<run_name>.")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_yaml(args.config)
    if args.train_csv is not None:
        cfg["data"]["train_csv"] = args.train_csv
    if args.val_csv is not None:
        cfg["data"]["val_csv"] = args.val_csv
    if args.save_dir is not None:
        cfg["train"]["save_dir"] = args.save_dir

    run_name = cfg.get("run_name", "default_run")

    set_seed(int(cfg.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.save_dir is not None:
        save_dir = Path(args.save_dir)
        if not save_dir.is_absolute():
            save_dir = PROJECT_ROOT / save_dir
    else:
        save_dir = PROJECT_ROOT / "outputs" / run_name
    ensure_dir(save_dir)
    save_yaml(cfg, str(save_dir / "used_config.yaml"))

    log_file_path = save_dir / "run_log.txt"
    current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_file_path, "a", encoding="utf-8") as f:
        f.write("\n" + "="*50 + "\n")
        f.write(f"Run started at: {current_time}\n")
        f.write(f"Config: {args.config}\n")
        f.write("="*50 + "\n")

    image_size = int(cfg["data"]["image_size"])
    tfm1 = build_train_transforms(image_size, bool(cfg["data"].get("use_grayscale", False)))
    tfm2 = build_train_transforms(image_size, bool(cfg["data"].get("use_grayscale", False)))
    train_csv = PROJECT_ROOT / cfg["data"]["train_csv"] if not Path(cfg["data"]["train_csv"]).is_absolute() else Path(cfg["data"]["train_csv"])
    ds = PalmManifestDataset(
        str(train_csv),
        transform=tfm1,
        transform_view2=tfm2,
        path_column=cfg["data"].get("path_column", "image_path"),
        label_column=cfg["data"].get("label_column", "label"),
        train_mode=True,
        only_label=cfg["data"].get("train_only_real_label", None),
    )
    loader = DataLoader(
        ds,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["data"].get("num_workers", 4)),
        pin_memory=True,
        drop_last=True,
    )

    val_loader = None
    if cfg["data"].get("val_csv") is not None:
        val_csv = PROJECT_ROOT / cfg["data"]["val_csv"] if not Path(cfg["data"]["val_csv"]).is_absolute() else Path(cfg["data"]["val_csv"])
        tfm_val = build_test_transforms(image_size, bool(cfg["data"].get("use_grayscale", False)))
        ds_val = PalmManifestDataset(
            str(val_csv),
            transform=tfm_val,
            path_column=cfg["data"].get("path_column", "image_path"),
            label_column=cfg["data"].get("label_column", "label"),
            train_mode=False,
        )
        val_loader = DataLoader(
            ds_val,
            batch_size=int(cfg["test"].get("batch_size", 32)) if "test" in cfg else 32,
            shuffle=False,
            num_workers=int(cfg["data"].get("num_workers", 4)),
            pin_memory=True,
        )

    model = build_model_from_config(cfg).to(device)
    embed_dim = int(cfg["model"].get("embed_dim", 192))
    oc_loss_fn = OneClassCenterLoss(
        dim=embed_dim,
        momentum=float(cfg["loss"].get("oneclass_momentum", 0.05)),
        normalize=bool(cfg["score"].get("normalize_embeddings", True)),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"].get("weight_decay", 0.05)),
    )

    epochs = int(cfg["train"]["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=float(cfg["train"].get("min_lr", 1e-6))
    )

    scaler = GradScaler(enabled=bool(cfg["train"].get("amp", True)) and device.type == "cuda")

    best_loss = float("inf")
    global_step = 0
    loss_cfg = cfg["loss"]
    mask_cfg = cfg["mask"]

    stage1_max_epochs = int(cfg["train"].get("stage1_max_epochs", 15))
    stage2_epochs = int(cfg["train"].get("stage2_epochs", 10))
    skip_stage2 = bool(cfg["train"].get("skip_stage2", False))
    skip_stage3 = bool(cfg["train"].get("skip_stage3", False))

    current_stage = 1
    best_psnr = -1.0
    psnr_patience = 0
    max_patience = int(cfg["train"].get("stage1_patience", 3))

    stage2_start_epoch = 0
    stage3_patience = 0
    stage3_max_patience = 10

    for epoch in range(1, int(cfg["train"]["epochs"]) + 1):
        torch.cuda.empty_cache()
        model.train()
        running = 0.0

        enable_oc = (current_stage >= 2) and not skip_stage2
        enable_aug = (current_stage >= 2) and bool(cfg["train"].get("enable_aug_pass", True))
        enable_cf = (current_stage >= 3) and bool(cfg["train"].get("enable_cf_pass", True))

        pbar = tqdm(loader, desc=f"{STAGE_NAMES[current_stage]} | epoch {epoch}")
        for batch in pbar:
            x = batch["image"].to(device, non_blocking=True)
            x_aug = batch["image_aug"].to(device, non_blocking=True)
            mask = make_patch_mask(
                x.shape[0], x.shape[-2], x.shape[-1],
                int(mask_cfg.get("patch_size", 16)),
                float(mask_cfg.get("mask_ratio", 0.35)),
                device,
            )
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=scaler.is_enabled()):
                out = model(x, mask=mask)

                # PCL (Sec. 3.4, Eq. 7-10): x=X, recon=X_hat, mask=M
                rec_l1, rec_grad = masked_reconstruction_loss(x, out["recon"], mask)
                loss_rec = rec_l1 * float(loss_cfg.get("lambda_rec", 1.0)) + rec_grad * float(loss_cfg.get("lambda_grad", 0.5))   # L_rec
                loss_cs = cross_scale_consistency_loss(out["pred_micro"], out["micro_map"], out["gate"]) * float(loss_cfg.get("lambda_cs", 1.0))   # L_cs

                loss_gate = 0.0
                if bool(loss_cfg.get("enable_gate", True)):
                    loss_gate = gate_border_regularizer(out["gate"]) * float(loss_cfg.get("lambda_gate", 0.03))   # L_gate

                loss_val = loss_rec + loss_cs + loss_gate   # L_S1

                # GNM (Sec. 3.4, Eq. 11-13)
                if enable_oc:
                    loss_oc = oc_loss_fn(out["z"], update=True) * float(loss_cfg.get("lambda_oc", 0.2))   # L_oc compactness: lambda_c*||z_i-mu_z||^2
                    loss_var = variance_regularizer(out["z"], float(loss_cfg.get("variance_margin", 0.2))) * float(loss_cfg.get("lambda_var", 0.05))   # L_oc variance: lambda_v*max(0,m_v-sigma_d)
                    loss_val = loss_val + loss_oc + loss_var   # L_S2

                loss_aug_disp = 0.0
                if enable_aug:
                    out_aug = model(x_aug, mask=None)
                    loss_aug_val = embedding_consistency_loss(out["z"], out_aug["z"]) * float(loss_cfg.get("lambda_aug", 0.2))   # L_aug: ||z_i-z_i'||^2
                    loss_val = loss_val + loss_aug_val
                    loss_aug_disp = float(loss_aug_val.detach().cpu())

                # SAL (Sec. 3.4, Eq. 14-16)
                loss_cf_disp = 0.0
                if enable_cf:
                    x_cf, scm_gt = mask_guided_pseudo_spoof(x.detach())   # scm_gt=M_gt
                    out_cf = model(x_cf, mask=None)

                    scm_logits = out_cf["scm_logits"]   # M_hat (logits)
                    scm_pred = out_cf["scm_pred"]       # M_hat
                    recon_cf = out_cf["recon"]

                    error_map = torch.mean(torch.abs(x_cf - recon_cf), dim=1, keepdim=True)   # R_ps

                    loss_scm_bce = F.binary_cross_entropy_with_logits(scm_logits, scm_gt)   # L_scm: BCE(M_gt, M_hat)

                    loss_consistency = F.mse_loss(error_map, scm_pred.detach()) + F.mse_loss(scm_pred, error_map.detach())   # L_con: ||R_ps-sg(M_hat)||^2 + ||M_hat-sg(R_ps)||^2

                    loss_cf_val = (loss_scm_bce + loss_consistency) * float(loss_cfg.get("lambda_cf", 1.0))   # lambda_cf*(L_scm+L_con)
                    loss_val = loss_val + loss_cf_val   # L_S3
                    loss_cf_disp = float(loss_cf_val.detach().cpu())

            scaler.scale(loss_val).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            running += float(loss_val.detach().cpu())
            global_step += 1
            if global_step % int(cfg["train"].get("log_interval", 20)) == 0:
                postfix_dict = {
                    "loss": f"{float(loss_val.detach().cpu()):.4f}",
                    "rec": f"{float(loss_rec.detach().cpu()):.4f}",
                    "cs": f"{float(loss_cs.detach().cpu()):.4f}",
                }
                if enable_oc:
                    postfix_dict["oc"] = f"{float(loss_oc.detach().cpu()):.4f}"
                if enable_aug:
                    postfix_dict["aug"] = f"{loss_aug_disp:.4f}"
                if enable_cf:
                    postfix_dict["cf"] = f"{loss_cf_disp:.4f}"
                pbar.set_postfix(postfix_dict)

        avg_loss = running / max(1, len(loader))

        import gc
        gc.collect()
        torch.cuda.empty_cache()

        val_hter, val_auc = None, None
        val_mse_sum = 0.0
        val_psnr = 0.0

        if val_loader is not None:
            model.eval()
            val_scores = []
            val_labels = []
            num_val_batches = 0
            with torch.no_grad():
                for batch in tqdm(val_loader, desc=f"{STAGE_NAMES[current_stage]} | epoch {epoch} (val)", leave=False):
                    x_v = batch["image"].to(device, non_blocking=True)
                    lab_v = batch["label"].numpy()
                    mask_v = make_patch_mask(
                        x_v.shape[0], x_v.shape[-2], x_v.shape[-1],
                        int(mask_cfg.get("patch_size", 16)),
                        0.0,
                        device,
                    )
                    out_v = model(x_v, mask=mask_v)

                    mse = torch.nn.functional.mse_loss(out_v["recon"], x_v)
                    val_mse_sum += float(mse.cpu())
                    num_val_batches += 1

                    if current_stage >= 2 and bool(oc_loss_fn.initialized.item()):
                        score_dict = anomaly_score(out_v, x_v, mask_v, oc_loss_fn.center.detach(), cfg.get("score", {}))
                        val_scores.extend(score_dict["score"].cpu().numpy())
                        val_labels.extend(lab_v)

            val_psnr = 10.0 * math.log10(1.0 / ((val_mse_sum / max(1, num_val_batches)) + 1e-8))

            val_labels = np.array(val_labels)
            val_scores = np.array(val_scores)
            valid_mask = val_labels >= 0

            if current_stage >= 2 and len(np.unique(val_labels[valid_mask])) == 2:
                fpr, tpr, thresh = roc_curve(val_labels[valid_mask], val_scores[valid_mask])
                fnr = 1 - tpr
                eer_idx = np.nanargmin(np.absolute((fnr - fpr)))
                apcer = fnr[eer_idx]
                bpcer = fpr[eer_idx]
                val_hter = (apcer + bpcer) / 2.0
                val_auc = roc_auc_score(val_labels[valid_mask], val_scores[valid_mask])

        if current_stage == 1:
            if val_psnr - best_psnr < 0.25:
                psnr_patience += 1
            else:
                best_psnr = val_psnr
                psnr_patience = 0

            if psnr_patience >= max_patience or epoch >= stage1_max_epochs:
                model.eval()
                all_z = []
                with torch.no_grad():
                    for batch in loader:
                        x_c = batch["image"].to(device, non_blocking=True)
                        out_c = model(x_c, mask=None)
                        all_z.append(out_c["z"].detach())
                all_z = torch.cat(all_z, dim=0)
                oc_loss_fn.update_center(all_z)

                if skip_stage2 and skip_stage3:
                    current_stage = 2
                    stage2_start_epoch = 99999
                elif skip_stage2:
                    current_stage = 3
                elif skip_stage3:
                    current_stage = 2
                    stage2_start_epoch = epoch
                else:
                    current_stage = 2
                    stage2_start_epoch = epoch

        elif current_stage == 2:
            if not skip_stage3 and epoch - stage2_start_epoch >= stage2_epochs:
                current_stage = 3

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        ckpt = {
            "epoch": epoch,
            "current_stage": current_stage,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "center": oc_loss_fn.center.detach().cpu(),
            "center_initialized": bool(oc_loss_fn.initialized.item()),
            "cfg": cfg,
            "avg_loss": avg_loss,
            "val_hter": val_hter,
            "val_auc": val_auc,
            "val_psnr": val_psnr
        }
        torch.save(ckpt, save_dir / "last.pt")

        is_best = False
        log_line = ""
        if current_stage >= 2 and val_hter is not None:
            if val_hter < best_loss:
                best_loss = val_hter
                is_best = True
            log_line = f"[{STAGE_NAMES[current_stage]}] epoch={epoch} lr={current_lr:.2e} loss={avg_loss:.4f} | val_PSNR={val_psnr:.2f}dB val_AUC={val_auc*100:.2f}% val_HTER={val_hter*100:.2f}% (best={best_loss*100:.2f}%)"
        else:
            log_line = f"[PCL] epoch={epoch} lr={current_lr:.2e} loss={avg_loss:.6f} | val_PSNR={val_psnr:.2f}dB"

        with open(log_file_path, "a", encoding="utf-8") as f:
            f.write(f"{datetime.datetime.now().strftime('%H:%M:%S')} - {log_line}\n")

        if is_best:
            torch.save(ckpt, save_dir / "best.pt")
            if current_stage >= 3:
                stage3_patience = 0
        else:
            if current_stage >= 3:
                stage3_patience += 1
                if stage3_patience >= stage3_max_patience:
                    early_stop_msg = f">>> Early stop: SAL showed no improvement for {stage3_max_patience} epochs <<<"
                    with open(log_file_path, "a", encoding="utf-8") as f:
                        f.write(f"{datetime.datetime.now().strftime('%H:%M:%S')} - {early_stop_msg}\n")
                    break

    print(f"Training finished. Checkpoints saved to: {save_dir}")

if __name__ == "__main__":
    main()
