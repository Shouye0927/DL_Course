import argparse
import os
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from test_loader import build_pairs, MinecraftDepthDataset
from depth_masks import valid_mask
from midas_model import build_midas_small, save_checkpoint


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_metrics(pred, target, max_depth=100.0, valid=None):
    # pred, target: [B, 1, H, W]；valid 為 None 時沿用舊定義（含天空）
    if valid is None:
        valid = (target > 1e-3) & (target < max_depth) & torch.isfinite(target)
    valid = valid & torch.isfinite(pred)
    p = pred[valid]
    t = target[valid]
    if p.numel() == 0:
        return {"rmse": float("nan"), "abs_rel": float("nan"), "delta1": float("nan")}

    rmse = torch.sqrt(F.mse_loss(p, t)).item()
    abs_rel = torch.mean(torch.abs(p - t) / t).item()
    ratio = torch.maximum(p / t, t / p)
    delta1 = torch.mean((ratio < 1.25).float()).item()
    return {"rmse": rmse, "abs_rel": abs_rel, "delta1": delta1}


def save_qualitative_grid(rgb_b, gt_b, pred_b, out_path="outputs/baseline_vis.png", n=4):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    n = min(n, rgb_b.size(0))
    fig, axes = plt.subplots(n, 3, figsize=(10, 3 * n))
    if n == 1:
        axes = axes[None, :]

    for i in range(n):
        rgb_img = rgb_b[i].permute(1, 2, 0).cpu().numpy()
        gt_img = gt_b[i, 0].cpu().numpy()
        pred_img = pred_b[i, 0].cpu().numpy()

        axes[i, 0].imshow(np.clip(rgb_img, 0, 1))
        axes[i, 0].set_title("RGB")
        axes[i, 0].axis("off")

        im1 = axes[i, 1].imshow(gt_img, cmap="inferno")
        axes[i, 1].set_title("GT Depth")
        axes[i, 1].axis("off")
        plt.colorbar(im1, ax=axes[i, 1], fraction=0.046, pad=0.04)

        im2 = axes[i, 2].imshow(pred_img, cmap="inferno")
        axes[i, 2].set_title("Pred Depth (Baseline)")
        axes[i, 2].axis("off")
        plt.colorbar(im2, ax=axes[i, 2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args():
    ap = argparse.ArgumentParser(description="MiDaS-Small deterministic baseline")
    ap.add_argument("--no-sky-mask", action="store_true",
                    help="訓練 loss 不排除天空（舊版行為），輸出檔名不加 _skymask")
    ap.add_argument("--head", choices=("metric", "legacy"), default="metric",
                    help="metric：重新初始化輸出層、移除 ReLU（預設）；legacy：舊版原樣 MiDaS 頭")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--subset", type=int, default=2000, help="使用的影像對數量（train/val 8:2）")
    ap.add_argument("--out-dir", default="outputs")
    return ap.parse_args()


def main():
    args = parse_args()
    use_sky_mask = not args.no_sky_mask
    suffix = ("_skymask" if use_sky_mask else "") + ("_metrichead" if args.head == "metric" else "")
    out_dir = args.out_dir

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print(f"Sky mask in training loss: {use_sky_mask} | Head: {args.head}")

    pairs = build_pairs()
    random.shuffle(pairs)
    subset_pairs = pairs[:args.subset]  # 預設 2000 筆快速跑通，確認正常後可改為全量
    split_idx = int(0.8 * len(subset_pairs))
    train_pairs = subset_pairs[:split_idx]
    val_pairs = subset_pairs[split_idx:]

    img_size = (256, 256)
    train_ds = MinecraftDepthDataset(train_pairs, img_size=img_size)
    val_ds = MinecraftDepthDataset(val_pairs, img_size=img_size)

    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0)

    # 載入 MiDaS_small；metric 頭會重新初始化最後一層並移除結尾 ReLU（見 midas_model.py）
    model = build_midas_small(head=args.head, pretrained=True)
    model.to(device)

    if args.head == "metric":
        # 新初始化的輸出層用較大的學習率，其餘預訓練權重維持 1e-4
        head_params = list(model.scratch.output_conv.parameters())
        head_ids = {id(p) for p in head_params}
        base_params = [p for p in model.parameters() if id(p) not in head_ids]
        optimizer = torch.optim.AdamW(
            [{"params": base_params, "lr": 1e-4}, {"params": head_params, "lr": 1e-3}],
            weight_decay=1e-4,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    epochs = args.epochs
    train_losses, val_losses = [], []
    os.makedirs(out_dir, exist_ok=True)

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        n_tr = 0
        for batch in train_loader:
            rgb = batch["rgb"].to(device)
            depth = batch["depth"].to(device)
            valid = valid_mask(depth, exclude_sky=use_sky_mask)
            if not valid.any():
                continue

            optimizer.zero_grad()
            pred = model(rgb)
            if pred.ndim == 3:
                pred = pred.unsqueeze(1)
            pred = F.interpolate(pred, size=depth.shape[-2:], mode="bilinear", align_corners=False)
            pred_depth = F.softplus(pred) + 1e-3

            # 確定性 Baseline 損失（L1 + MSE 混合，數值較穩）
            loss = F.l1_loss(pred_depth[valid], depth[valid]) + 0.1 * F.mse_loss(pred_depth[valid], depth[valid])
            loss.backward()
            optimizer.step()
            tr_loss_sum += loss.item()
            n_tr += 1

        tr_loss = tr_loss_sum / max(n_tr, 1)
        train_losses.append(tr_loss)

        model.eval()
        va_loss_sum = 0.0
        n_va = 0
        metrics_acc = {"rmse": 0.0, "abs_rel": 0.0, "delta1": 0.0}
        last_vis = None

        with torch.no_grad():
            for batch in val_loader:
                rgb = batch["rgb"].to(device)
                depth = batch["depth"].to(device)
                # 驗證一律排除天空，兩種訓練設定才能公平比較
                valid = valid_mask(depth, exclude_sky=True)
                if not valid.any():
                    continue

                pred = model(rgb)
                if pred.ndim == 3:
                    pred = pred.unsqueeze(1)
                pred = F.interpolate(pred, size=depth.shape[-2:], mode="bilinear", align_corners=False)
                pred_depth = F.softplus(pred) + 1e-3

                v_loss = F.l1_loss(pred_depth[valid], depth[valid])
                va_loss_sum += v_loss.item()
                n_va += 1

                m = compute_metrics(pred_depth, depth, valid=valid)
                for k in metrics_acc:
                    metrics_acc[k] += m[k]

                if last_vis is None:
                    last_vis = (rgb, depth, pred_depth)

        va_loss = va_loss_sum / max(n_va, 1)
        val_losses.append(va_loss)
        n_val = max(n_va, 1)
        print(
            f"Epoch {ep}/{epochs} | Train Loss: {tr_loss:.4f} | Val L1 (non-sky): {va_loss:.4f} | "
            f"RMSE: {metrics_acc['rmse']/n_val:.3f} | AbsRel: {metrics_acc['abs_rel']/n_val:.3f} | "
            f"delta<1.25: {metrics_acc['delta1']/n_val:.3f}"
        )

        if last_vis is not None:
            save_qualitative_grid(last_vis[0], last_vis[1], last_vis[2],
                                  os.path.join(out_dir, f"vis{suffix}_ep{ep}.png"))

    # 畫 Loss 曲線
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, epochs + 1), train_losses, marker="o", label="Train Loss")
    plt.plot(range(1, epochs + 1), val_losses, marker="s", label="Val L1 Loss (non-sky)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"MiDaS-Small Baseline (sky mask: {use_sky_mask}, head: {args.head})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    curve_path = os.path.join(out_dir, f"loss_curve{suffix}.png")
    ckpt_path = os.path.join(out_dir, f"midas_small_baseline{suffix}.pt")
    plt.savefig(curve_path, dpi=150)
    plt.close()
    save_checkpoint(model, ckpt_path, args.head)
    print(f"Saved {curve_path} and {ckpt_path}")


if __name__ == "__main__":
    main()