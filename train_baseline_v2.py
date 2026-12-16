"""MiDaS-Small deterministic baseline v2.

針對 doc.doc 盤點的原始 train_baseline.py 問題進行優化：
1. 模型頭修正（已由 midas_model.py 的 head="metric" 完成）：
   重新初始化最後一層 Conv2d(32->1) 並移除結尾 ReLU，避免卡死在 softplus(0) 與 disparity 方向反轉。
2. 補上 ImageNet 輸入標準化：對齊 MiDaS_small 預訓練骨幹的 small_transform 分布。
3. 訓練規模與優化策略升級：
   - 支援全量 12,000 筆資料並切分獨立的 train / val / test（80% / 10% / 10%）
   - 加入訓練集隨機水平翻轉資料增強（RGB 與 Depth 同步翻轉）
   - 加入 CosineAnnealingLR 學習率排程、梯度裁剪與可選 AMP 混合精度加速
   - 依驗證集 non-sky L1 保存最佳權重（_best.pt），並於結束後自動在 test split 產出完整評估與誤差圖
"""
import argparse
import json
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF

from depth_masks import valid_mask
from eval_baseline import (
    accumulate,
    compute_global_stats,
    new_acc,
    print_group,
    save_error_visualization,
)
from midas_model import build_midas_small, load_checkpoint, save_checkpoint
from test_loader import MinecraftDepthDataset, build_pairs
from train_baseline import compute_metrics, save_qualitative_grid, set_seed

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class BaselineV2Dataset(Dataset):
    """包裝 MinecraftDepthDataset，加上同步水平翻轉增強與 ImageNet 標準化。"""

    def __init__(self, pairs, img_size=(256, 256), augment=False, normalize=True):
        self.base = MinecraftDepthDataset(pairs, img_size=img_size)
        self.augment = augment
        self.normalize = normalize

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        sample = self.base[idx]
        rgb = sample["rgb"]
        depth = sample["depth"]

        if self.augment and random.random() < 0.5:
            rgb = TF.hflip(rgb)
            depth = TF.hflip(depth)

        if self.normalize:
            rgb = TF.normalize(rgb, mean=IMAGENET_MEAN, std=IMAGENET_STD)

        return {"rgb": rgb, "depth": depth}


def denormalize_rgb(rgb_batch, normalized=True):
    """將標準化後的 RGB 還原回 [0, 1] 以便視覺化。"""
    if not normalized:
        return rgb_batch
    mean = torch.tensor(IMAGENET_MEAN, device=rgb_batch.device, dtype=rgb_batch.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=rgb_batch.device, dtype=rgb_batch.dtype).view(1, 3, 1, 1)
    return torch.clamp(rgb_batch * std + mean, 0.0, 1.0)


def split_pairs(pairs, subset=0, val_ratio=0.1, test_ratio=0.1):
    """可重現的 train / val / test 切分；subset <= 0 時使用全量資料。"""
    if subset and subset > 0:
        pairs = pairs[:subset]
    n = len(pairs)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    n_train = n - n_val - n_test
    if n_train <= 0 or n_val <= 0:
        raise ValueError(f"資料筆數過少（{n}），無法切分 train/val/test")
    train_pairs = pairs[:n_train]
    val_pairs = pairs[n_train:n_train + n_val]
    test_pairs = pairs[n_train + n_val:] if n_test > 0 else val_pairs
    return train_pairs, val_pairs, test_pairs


def predict_depth(model, rgb, target_hw):
    pred = model(rgb)
    if pred.ndim == 3:
        pred = pred.unsqueeze(1)
    pred = F.interpolate(pred.float(), size=target_hw, mode="bilinear", align_corners=False)
    return F.softplus(pred) + 1e-3


def evaluate_split(model, loader, device, normalized=True, vis_path=None):
    """在指定切分上計算與 eval_baseline.py 相容的整體及分距指標。"""
    model.eval()
    va_l1_sum = 0.0
    n_batches = 0
    batch_acc = {"rmse": 0.0, "abs_rel": 0.0, "delta1": 0.0}
    acc_non_sky = new_acc()
    acc_with_sky = new_acc()
    vis_sample = None

    with torch.no_grad():
        for batch in loader:
            rgb = batch["rgb"].to(device)
            depth = batch["depth"].to(device)
            pred_depth = predict_depth(model, rgb, depth.shape[-2:])

            finite = torch.isfinite(pred_depth)
            with_sky = valid_mask(depth, exclude_sky=False) & finite
            non_sky = valid_mask(depth, exclude_sky=True) & finite

            if non_sky.any():
                va_l1_sum += F.l1_loss(pred_depth[non_sky], depth[non_sky]).item()
                m = compute_metrics(pred_depth, depth, valid=non_sky)
                for k in batch_acc:
                    batch_acc[k] += m[k]
                n_batches += 1

            accumulate(acc_non_sky, pred_depth, depth, non_sky)
            accumulate(acc_with_sky, pred_depth, depth, with_sky)

            if vis_sample is None:
                vis_rgb = denormalize_rgb(rgb, normalized=normalized).cpu()
                vis_sample = (vis_rgb, depth.cpu(), pred_depth.cpu())

    n_b = max(n_batches, 1)
    batch_avg = {
        "val_l1": va_l1_sum / n_b,
        "rmse": batch_acc["rmse"] / n_b,
        "abs_rel": batch_acc["abs_rel"] / n_b,
        "delta1": batch_acc["delta1"] / n_b,
    }
    non_sky_res = {b: compute_global_stats(s) for b, s in acc_non_sky.items()}
    with_sky_res = {b: compute_global_stats(s) for b, s in acc_with_sky.items()}

    if vis_path is not None and vis_sample is not None:
        save_error_visualization(vis_sample[0], vis_sample[1], vis_sample[2], vis_path)

    return batch_avg, non_sky_res, with_sky_res, vis_sample


def parse_args():
    ap = argparse.ArgumentParser(description="MiDaS-Small deterministic baseline v2")
    ap.add_argument("--no-sky-mask", action="store_true", help="訓練 loss 不排除天空")
    ap.add_argument("--no-imagenet-norm", action="store_true", help="關閉 ImageNet 輸入標準化（對照消融用）")
    ap.add_argument("--no-aug", action="store_true", help="關閉訓練集隨機水平翻轉增強")
    ap.add_argument("--no-amp", action="store_true", help="關閉 CUDA 混合精度訓練")
    ap.add_argument("--head", choices=("metric", "legacy"), default="metric")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--subset", type=int, default=0, help="使用的影像對數；<=0 表示全量 12,000 筆")
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--test-ratio", type=float, default=0.1)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--eval-only", action="store_true", help="僅載入 --ckpt 評估 test split")
    ap.add_argument("--ckpt", default="", help="--eval-only 時指定 checkpoint 路徑")
    return ap.parse_args()


def main():
    args = parse_args()
    use_sky_mask = not args.no_sky_mask
    use_norm = not args.no_imagenet_norm
    use_aug = not args.no_aug
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and (not args.no_amp)
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and (amp_dtype == torch.float16)

    pairs = build_pairs()
    random.shuffle(pairs)
    train_pairs, val_pairs, test_pairs = split_pairs(
        pairs, subset=args.subset, val_ratio=args.val_ratio, test_ratio=args.test_ratio
    )

    img_size = (args.img_size, args.img_size)
    print(f"Using device: {device} | AMP: {use_amp} ({amp_dtype if use_amp else 'fp32'})")
    print(
        f"Split -> train: {len(train_pairs)}, val: {len(val_pairs)}, test: {len(test_pairs)} "
        f"| img_size: {img_size}"
    )
    print(
        f"Head: {args.head} | Sky mask: {use_sky_mask} | "
        f"ImageNet norm: {use_norm} | HFlip aug: {use_aug}"
    )

    train_ds = BaselineV2Dataset(train_pairs, img_size=img_size, augment=use_aug, normalize=use_norm)
    val_ds = BaselineV2Dataset(val_pairs, img_size=img_size, augment=False, normalize=use_norm)
    test_ds = BaselineV2Dataset(test_pairs, img_size=img_size, augment=False, normalize=use_norm)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    best_ckpt = os.path.join(out_dir, "midas_small_baseline_v2_best.pt")
    last_ckpt = os.path.join(out_dir, "midas_small_baseline_v2_last.pt")

    if args.eval_only:
        ckpt_path = args.ckpt or best_ckpt
        model, head = load_checkpoint(ckpt_path, map_location=device)
        if head == "nig":
            raise SystemExit("This is an NIG checkpoint; use eval_evidential.py instead.")
        model.to(device)
        err_path = os.path.join(out_dir, "eval_baseline_v2_error.png")
        batch_avg, non_sky_res, with_sky_res, _ = evaluate_split(
            model,
            test_loader,
            device,
            normalized=use_norm,
            vis_path=err_path,
        )
        metrics_path = os.path.join(out_dir, "eval_baseline_v2_metrics.json")
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "checkpoint": ckpt_path,
                    "config": vars(args),
                    "test_batch_averaged_non_sky": batch_avg,
                    "test_global_pixel_metrics_non_sky": non_sky_res,
                    "test_global_pixel_metrics_with_sky_legacy": with_sky_res,
                },
                f,
                indent=2,
            )
        print_group("Test Metrics (non-sky, primary)", non_sky_res)
        print_group("Test Metrics (with sky, legacy)", with_sky_res)
        print(f"\nSaved {metrics_path} and {err_path}")
        return

    model = build_midas_small(head=args.head, pretrained=True)
    model.to(device)

    if args.head == "metric":
        head_params = list(model.scratch.output_conv.parameters())
        head_ids = {id(p) for p in head_params}
        base_params = [p for p in model.parameters() if id(p) not in head_ids]
        optimizer = torch.optim.AdamW(
            [{"params": base_params, "lr": 1e-4}, {"params": head_params, "lr": 1e-3}],
            weight_decay=1e-4,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1), eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    history = {"train_loss": [], "val_l1": [], "val_rmse": [], "val_abs_rel": [], "val_delta1": []}
    best_val_l1 = float("inf")
    best_epoch = 0

    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        n_tr = 0
        stepped_in_epoch = False
        for batch in train_loader:
            rgb = batch["rgb"].to(device)
            depth = batch["depth"].to(device)
            valid = valid_mask(depth, exclude_sky=use_sky_mask)
            if not valid.any():
                continue

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                pred_depth = predict_depth(model, rgb, depth.shape[-2:])
                loss = F.l1_loss(pred_depth[valid], depth[valid]) + 0.1 * F.mse_loss(pred_depth[valid], depth[valid])

            if use_scaler:
                prev_scale = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= prev_scale:
                    stepped_in_epoch = True
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                stepped_in_epoch = True

            tr_loss_sum += loss.item()
            n_tr += 1

        if stepped_in_epoch:
            scheduler.step()
        tr_loss = tr_loss_sum / max(n_tr, 1)

        val_batch, _, _, vis_sample = evaluate_split(model, val_loader, device, normalized=use_norm)
        history["train_loss"].append(tr_loss)
        history["val_l1"].append(val_batch["val_l1"])
        history["val_rmse"].append(val_batch["rmse"])
        history["val_abs_rel"].append(val_batch["abs_rel"])
        history["val_delta1"].append(val_batch["delta1"])

        print(
            f"Epoch {ep:02d}/{args.epochs} | LR: {scheduler.get_last_lr()[0]:.2e} | "
            f"Train Loss: {tr_loss:.4f} | Val L1 (non-sky): {val_batch['val_l1']:.4f} | "
            f"RMSE: {val_batch['rmse']:.3f} | AbsRel: {val_batch['abs_rel']:.3f} | "
            f"delta<1.25: {val_batch['delta1']:.3f}"
        )

        if val_batch["val_l1"] < best_val_l1:
            best_val_l1 = val_batch["val_l1"]
            best_epoch = ep
            save_checkpoint(model, best_ckpt, args.head)
            if vis_sample is not None:
                save_qualitative_grid(
                    vis_sample[0], vis_sample[1], vis_sample[2],
                    os.path.join(out_dir, "vis_v2_best.png"),
                )

    save_checkpoint(model, last_ckpt, args.head)

    # 畫收斂曲線
    epochs_x = range(1, args.epochs + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs_x, history["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(epochs_x, history["val_l1"], marker="s", label="Val L1 (non-sky)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs_x, history["val_abs_rel"], marker="o", label="Val AbsRel")
    axes[1].plot(epochs_x, history["val_delta1"], marker="^", label="Val delta<1.25")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(f"MiDaS-Small Baseline v2 (best epoch: {best_epoch}, norm: {use_norm})")
    plt.tight_layout()
    curve_path = os.path.join(out_dir, "loss_curve_v2.png")
    plt.savefig(curve_path, dpi=150)
    plt.close(fig)

    # 以最佳驗證權重在獨立 test split 做最終評估
    best_model, _ = load_checkpoint(best_ckpt, map_location=device)
    best_model.to(device)
    err_path = os.path.join(out_dir, "eval_baseline_v2_error.png")
    test_batch, test_non_sky, test_with_sky, _ = evaluate_split(
        best_model,
        test_loader,
        device,
        normalized=use_norm,
        vis_path=err_path,
    )

    summary = {
        "config": vars(args),
        "best_epoch": best_epoch,
        "best_val_l1": best_val_l1,
        "history": history,
        "test_batch_averaged_non_sky": test_batch,
        "test_global_pixel_metrics_non_sky": test_non_sky,
        "test_global_pixel_metrics_with_sky_legacy": test_with_sky,
    }
    metrics_path = os.path.join(out_dir, "eval_baseline_v2_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nBest epoch: {best_epoch} (Val L1: {best_val_l1:.4f}) -> {best_ckpt}")
    print_group("Test Metrics (non-sky, primary)", test_non_sky)
    print(f"Saved {curve_path}, {metrics_path}, and {err_path}")


if __name__ == "__main__":
    main()
