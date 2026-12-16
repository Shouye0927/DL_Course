"""Formal Deterministic MiDaS-Small Baseline Pipeline.

Self-contained baseline training and evaluation script for reporting:
1. Full dataset (12,000 pairs) with reproducible 80% / 10% / 10% (train / val / test) split.
2. Standard MiDaS-Small ImageNet normalization (matching small_transform in hubconf.py).
3. Zero-shot pretrained MiDaS-Small evaluation (per-image least-squares disparity alignment)
   as an out-of-the-box reference.
4. Fine-tuned deterministic MiDaS-Small baseline (metric 1-channel head without dead ReLU,
   sky mask in loss, horizontal flip augmentation, CosineAnnealingLR, bfloat16/fp16 AMP,
   and best validation checkpoint selection).
5. Comprehensive evaluation on the held-out test set (1,200 images) with publication-ready plots.
"""
import argparse
import json
import os
import random
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from depth_masks import sky_mask, valid_mask
from eval_baseline import accumulate, compute_global_stats, new_acc, print_group
from midas_model import build_midas_small, load_checkpoint, save_checkpoint
from test_loader import MinecraftDepthDataset, build_pairs
from train_baseline import compute_metrics, set_seed

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class FormalBaselineDataset(Dataset):
    """Deterministic baseline dataset with ImageNet normalization and optional hflip."""

    def __init__(self, pairs, img_size=(256, 256), augment=False):
        self.base = MinecraftDepthDataset(pairs, img_size=img_size)
        self.augment = augment

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        sample = self.base[idx]
        rgb = sample["rgb"]
        depth = sample["depth"]

        if self.augment and random.random() < 0.5:
            rgb = TF.hflip(rgb)
            depth = TF.hflip(depth)

        rgb = TF.normalize(rgb, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        return {"rgb": rgb, "depth": depth}


def denormalize_rgb(rgb_batch):
    mean = torch.tensor(IMAGENET_MEAN, device=rgb_batch.device, dtype=rgb_batch.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=rgb_batch.device, dtype=rgb_batch.dtype).view(1, 3, 1, 1)
    return torch.clamp(rgb_batch * std + mean, 0.0, 1.0)


def split_dataset(pairs, subset=0, val_ratio=0.1, test_ratio=0.1):
    if subset and subset > 0:
        pairs = pairs[:subset]
    n = len(pairs)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    n_train = n - n_val - n_test
    return pairs[:n_train], pairs[n_train:n_train + n_val], pairs[n_train + n_val:]


def predict_metric_depth(model, rgb, target_hw):
    pred = model(rgb)
    if pred.ndim == 3:
        pred = pred.unsqueeze(1)
    pred = F.interpolate(pred.float(), size=target_hw, mode="bilinear", align_corners=False)
    return F.softplus(pred) + 1e-3


def align_disparity_to_depth(disp, gt_depth, mask):
    """Per-image least-squares scale & shift alignment in disparity space (Ranftl et al., 2020)."""
    aligned = torch.empty_like(disp)
    for i in range(disp.size(0)):
        m = mask[i, 0]
        if m.sum() < 10:
            aligned[i] = 5.0
            continue
        x = disp[i, 0, m]
        y = 1.0 / gt_depth[i, 0, m]
        # Solve min_{s, t} || s * x + t - y ||^2
        a00 = torch.sum(x * x)
        a01 = torch.sum(x)
        a11 = float(x.numel())
        b0 = torch.sum(x * y)
        b1 = torch.sum(y)
        det = a00 * a11 - a01 * a01
        if det.abs() < 1e-8:
            s = torch.tensor(1.0, device=disp.device)
            t = torch.mean(y) - torch.mean(x)
        else:
            s = (a11 * b0 - a01 * b1) / det
            t = (a00 * b1 - a01 * b0) / det
            if s <= 0:
                s = torch.tensor(1e-3, device=disp.device)
                t = torch.mean(y) - s * torch.mean(x)
        pred_disp = torch.clamp(s * disp[i] + t, min=1.0 / 100.0, max=1.0 / 1e-3)
        aligned[i] = 1.0 / pred_disp
    return aligned


def evaluate_model(model, loader, device, zeroshot=False):
    model.eval()
    l1_sum = 0.0
    n_batches = 0
    batch_acc = {"rmse": 0.0, "abs_rel": 0.0, "delta1": 0.0}
    acc_non_sky = new_acc()
    acc_with_sky = new_acc()
    acc_sky = new_acc()
    vis_sample = None

    with torch.no_grad():
        for batch in loader:
            rgb = batch["rgb"].to(device, non_blocking=True)
            depth = batch["depth"].to(device, non_blocking=True)

            finite_gt = torch.isfinite(depth)
            with_sky = valid_mask(depth, exclude_sky=False)
            non_sky = valid_mask(depth, exclude_sky=True)
            sky = with_sky & sky_mask(depth)

            if zeroshot:
                raw = model(rgb)
                if raw.ndim == 3:
                    raw = raw.unsqueeze(1)
                raw = F.interpolate(raw.float(), size=depth.shape[-2:], mode="bilinear", align_corners=False)
                pred_depth = align_disparity_to_depth(raw, depth, non_sky)
            else:
                pred_depth = predict_metric_depth(model, rgb, depth.shape[-2:])

            finite = torch.isfinite(pred_depth) & finite_gt
            with_sky_f = with_sky & finite
            non_sky_f = non_sky & finite
            sky_f = sky & finite

            if non_sky_f.any():
                l1_sum += F.l1_loss(pred_depth[non_sky_f], depth[non_sky_f]).item()
                m = compute_metrics(pred_depth, depth, valid=non_sky_f)
                for k in batch_acc:
                    batch_acc[k] += m[k]
                n_batches += 1

            accumulate(acc_non_sky, pred_depth, depth, non_sky_f)
            accumulate(acc_with_sky, pred_depth, depth, with_sky_f)
            accumulate(acc_sky, pred_depth, depth, sky_f)

            if vis_sample is None:
                vis_sample = (denormalize_rgb(rgb).cpu(), depth.cpu(), pred_depth.cpu())

    n_b = max(n_batches, 1)
    batch_avg = {
        "val_l1": l1_sum / n_b,
        "rmse": batch_acc["rmse"] / n_b,
        "abs_rel": batch_acc["abs_rel"] / n_b,
        "delta1": batch_acc["delta1"] / n_b,
    }
    non_sky_res = {b: compute_global_stats(s) for b, s in acc_non_sky.items()}
    with_sky_res = {b: compute_global_stats(s) for b, s in acc_with_sky.items()}
    sky_res = compute_global_stats(acc_sky["overall"])
    return batch_avg, non_sky_res, with_sky_res, sky_res, vis_sample


def save_report_comparison_grid(rgb_b, gt_b, zs_b, ft_b, out_path, n=4):
    """Save RGB, GT Depth, Zero-Shot Pred, Fine-Tuned Pred, and Fine-Tuned Abs Error."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    n = min(n, rgb_b.size(0))
    fig, axes = plt.subplots(n, 5, figsize=(17.5, 3.2 * n))
    if n == 1:
        axes = axes[None, :]

    for i in range(n):
        rgb_img = rgb_b[i].permute(1, 2, 0).numpy()
        gt_img = gt_b[i, 0].numpy()
        zs_img = zs_b[i, 0].numpy()
        ft_img = ft_b[i, 0].numpy()
        sky = sky_mask(gt_b[i, 0]).numpy()
        err_img = np.abs(ft_img - gt_img)
        err_img[sky] = np.nan

        non_sky_vals = gt_img[~sky]
        vmax = max(float(np.percentile(non_sky_vals, 99)) if non_sky_vals.size else 40.0, 1.0)

        axes[i, 0].imshow(np.clip(rgb_img, 0, 1))
        axes[i, 0].set_title("RGB Input")
        axes[i, 0].axis("off")

        im1 = axes[i, 1].imshow(gt_img, cmap="inferno", vmin=0, vmax=vmax)
        axes[i, 1].set_title("GT Depth")
        axes[i, 1].axis("off")
        plt.colorbar(im1, ax=axes[i, 1], fraction=0.046, pad=0.04)

        im2 = axes[i, 2].imshow(zs_img, cmap="inferno", vmin=0, vmax=vmax)
        axes[i, 2].set_title("Zero-Shot MiDaS-Small")
        axes[i, 2].axis("off")
        plt.colorbar(im2, ax=axes[i, 2], fraction=0.046, pad=0.04)

        im3 = axes[i, 3].imshow(ft_img, cmap="inferno", vmin=0, vmax=vmax)
        axes[i, 3].set_title("Fine-Tuned Baseline")
        axes[i, 3].axis("off")
        plt.colorbar(im3, ax=axes[i, 3], fraction=0.046, pad=0.04)

        im4 = axes[i, 4].imshow(err_img, cmap="magma")
        axes[i, 4].set_title("Baseline Abs Error (non-sky)")
        axes[i, 4].axis("off")
        plt.colorbar(im4, ax=axes[i, 4], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def save_loss_curves(history, best_epoch, out_path):
    epochs_x = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    axes[0].plot(epochs_x, history["train_loss"], marker="o", label="Train Loss (L1 + 0.1*MSE)")
    axes[0].plot(epochs_x, history["val_l1"], marker="s", label="Val L1 (non-sky)")
    axes[0].axvline(best_epoch, color="gray", linestyle="--", alpha=0.7, label=f"Best Epoch ({best_epoch})")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs_x, history["val_abs_rel"], marker="o", color="tab:red", label="Val AbsRel")
    axes[1].plot(epochs_x, history["val_rmse"], marker="s", color="tab:purple", label="Val RMSE")
    axes[1].axvline(best_epoch, color="gray", linestyle="--", alpha=0.7)
    axes[1].set_xlabel("Epoch")
    axes[1].set_title("Validation Error Metrics (Lower is Better)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs_x, history["val_delta1"], marker="^", color="tab:green", label="Val delta < 1.25")
    axes[2].axvline(best_epoch, color="gray", linestyle="--", alpha=0.7)
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylim(0, 1)
    axes[2].set_title("Validation Accuracy (Higher is Better)")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("Formal Deterministic MiDaS-Small Baseline Convergence", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def parse_args():
    ap = argparse.ArgumentParser(description="Formal MiDaS-Small Deterministic Baseline")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--subset", type=int, default=0, help="0 = full 12,000 dataset")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--out-dir", default=os.path.join(SCRIPT_DIR, "outputs"))
    return ap.parse_args()


def main():
    args = parse_args()
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and (amp_dtype == torch.float16)
    pin_mem = device.type == "cuda"

    data_root = os.path.join(ROOT_DIR, "mc_depth_extracted", "data")
    pairs = build_pairs(data_root=data_root)
    random.shuffle(pairs)
    train_pairs, val_pairs, test_pairs = split_dataset(pairs, subset=args.subset, val_ratio=0.1, test_ratio=0.1)

    img_size = (args.img_size, args.img_size)
    print(f"Device: {device} | AMP: {use_amp} ({amp_dtype if use_amp else 'fp32'})")
    print(f"Dataset split -> train: {len(train_pairs)}, val: {len(val_pairs)}, test: {len(test_pairs)}")

    train_ds = FormalBaselineDataset(train_pairs, img_size=img_size, augment=True)
    val_ds = FormalBaselineDataset(val_pairs, img_size=img_size, augment=False)
    test_ds = FormalBaselineDataset(test_pairs, img_size=img_size, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin_mem,
    )

    # 1. Zero-shot pretrained MiDaS_small evaluation on held-out test split
    print("\n[1/3] Evaluating zero-shot pretrained MiDaS_small on test split...")
    zs_model = build_midas_small(head="legacy", pretrained=True).to(device)
    zs_batch, zs_non_sky, zs_with_sky, zs_sky, zs_vis = evaluate_model(
        zs_model, test_loader, device, zeroshot=True
    )
    del zs_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print_group("Zero-Shot MiDaS-Small Test Metrics (non-sky, disparity-aligned)", zs_non_sky)

    # 2. Train fine-tuned deterministic MiDaS_small baseline
    print("\n[2/3] Training fine-tuned deterministic MiDaS_small baseline...")
    model = build_midas_small(head="metric", pretrained=True).to(device)
    head_params = list(model.scratch.output_conv.parameters())
    head_ids = {id(p) for p in head_params}
    base_params = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW(
        [{"params": base_params, "lr": 1e-4}, {"params": head_params, "lr": 1e-3}],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_ckpt = os.path.join(out_dir, "midas_small_baseline_best.pt")
    last_ckpt = os.path.join(out_dir, "midas_small_baseline_last.pt")
    history = {"train_loss": [], "val_l1": [], "val_rmse": [], "val_abs_rel": [], "val_delta1": []}
    best_val_l1 = float("inf")
    best_epoch = 0

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_loss_sum = 0.0
        n_tr = 0
        stepped = False

        for batch in train_loader:
            rgb = batch["rgb"].to(device, non_blocking=True)
            depth = batch["depth"].to(device, non_blocking=True)
            valid = valid_mask(depth, exclude_sky=True)
            if not valid.any():
                continue

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                pred_depth = predict_metric_depth(model, rgb, depth.shape[-2:])
                loss = F.l1_loss(pred_depth[valid], depth[valid]) + 0.1 * F.mse_loss(pred_depth[valid], depth[valid])

            if use_scaler:
                prev_scale = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= prev_scale:
                    stepped = True
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                stepped = True

            tr_loss_sum += loss.item()
            n_tr += 1

        if stepped:
            scheduler.step()

        tr_loss = tr_loss_sum / max(n_tr, 1)
        val_batch, _, _, _, _ = evaluate_model(model, val_loader, device, zeroshot=False)

        history["train_loss"].append(tr_loss)
        history["val_l1"].append(val_batch["val_l1"])
        history["val_rmse"].append(val_batch["rmse"])
        history["val_abs_rel"].append(val_batch["abs_rel"])
        history["val_delta1"].append(val_batch["delta1"])

        if val_batch["val_l1"] < best_val_l1:
            best_val_l1 = val_batch["val_l1"]
            best_epoch = ep
            save_checkpoint(model, best_ckpt, "metric")

        ep_sec = time.time() - ep_t0
        print(
            f"Epoch {ep:02d}/{args.epochs} ({ep_sec:.1f}s) | LR: {scheduler.get_last_lr()[0]:.2e} | "
            f"Train Loss: {tr_loss:.4f} | Val L1: {val_batch['val_l1']:.4f} | "
            f"RMSE: {val_batch['rmse']:.3f} | AbsRel: {val_batch['abs_rel']:.3f} | "
            f"delta<1.25: {val_batch['delta1']:.3f}"
        )

    total_min = (time.time() - t0) / 60.0
    save_checkpoint(model, last_ckpt, "metric")

    # 3. Evaluate best checkpoint on held-out test split
    print(f"\n[3/3] Evaluating best checkpoint (epoch {best_epoch}) on held-out test split...")
    best_model, _ = load_checkpoint(best_ckpt, map_location=device)
    best_model.to(device)
    ft_batch, ft_non_sky, ft_with_sky, ft_sky, ft_vis = evaluate_model(
        best_model, test_loader, device, zeroshot=False
    )

    curve_path = os.path.join(out_dir, "loss_curve.png")
    vis_path = os.path.join(out_dir, "test_comparison_grid.png")
    json_path = os.path.join(out_dir, "baseline_results.json")

    save_loss_curves(history, best_epoch, curve_path)
    save_report_comparison_grid(ft_vis[0], ft_vis[1], zs_vis[2], ft_vis[2], vis_path, n=4)

    results = {
        "config": {
            "dataset": "JulianBvW/Minecraft-Depth-Images",
            "total_pairs": len(pairs),
            "split_counts": {"train": len(train_pairs), "val": len(val_pairs), "test": len(test_pairs)},
            "img_size": list(img_size),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "normalization": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
            "train_augmentation": "RandomHorizontalFlip(p=0.5)",
            "loss": "L1 + 0.1 * MSE (sky-masked, 1e-3 < d < 100.0)",
            "optimizer": "AdamW (backbone lr=1e-4, head lr=1e-3, wd=1e-4) + CosineAnnealingLR",
            "training_minutes": round(total_min, 2),
        },
        "best_epoch": best_epoch,
        "best_val_l1": best_val_l1,
        "history": history,
        "zeroshot_test": {
            "batch_averaged_non_sky": zs_batch,
            "global_non_sky": zs_non_sky,
            "global_with_sky_legacy": zs_with_sky,
            "sky_only": zs_sky,
        },
        "finetuned_test": {
            "batch_averaged_non_sky": ft_batch,
            "global_non_sky": ft_non_sky,
            "global_with_sky_legacy": ft_with_sky,
            "sky_only": ft_sky,
        },
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print_group("Fine-Tuned MiDaS-Small Test Metrics (non-sky, primary)", ft_non_sky)
    print_group("Fine-Tuned MiDaS-Small Test Metrics (with sky, legacy)", ft_with_sky)
    print(f"\nDone in {total_min:.2f} min. Outputs saved to {out_dir}")


if __name__ == "__main__":
    main()
