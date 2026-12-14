import os
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from test_loader import build_pairs, MinecraftDepthDataset


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_metrics(pred, target, max_depth=100.0):
    # pred, target: [B, 1, H, W]
    valid = (target > 1e-3) & (target < max_depth) & torch.isfinite(target) & torch.isfinite(pred)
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


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    pairs = build_pairs()
    random.shuffle(pairs)
    subset_pairs = pairs[:2000]  # 先用 2000 筆快速跑通，確認正常後可改為 pairs
    split_idx = int(0.8 * len(subset_pairs))
    train_pairs = subset_pairs[:split_idx]
    val_pairs = subset_pairs[split_idx:]

    img_size = (256, 256)
    train_ds = MinecraftDepthDataset(train_pairs, img_size=img_size)
    val_ds = MinecraftDepthDataset(val_pairs, img_size=img_size)

    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0)

    # 載入 MiDaS_small 並調整輸出為 1 通道正深度預測
    model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", pretrained=True)
    # 將最後一層卷積替換為輸出 1 通道
    if hasattr(model, "scratch") and hasattr(model.scratch, "output_conv"):
        last_conv = model.scratch.output_conv[-1]
        if isinstance(last_conv, nn.Conv2d):
            model.scratch.output_conv[-1] = nn.Conv2d(
                in_channels=last_conv.in_channels,
                out_channels=1,
                kernel_size=last_conv.kernel_size,
                stride=last_conv.stride,
                padding=last_conv.padding,
                bias=last_conv.bias is not None,
            )

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    epochs = 5
    train_losses, val_losses = [], []
    os.makedirs("outputs", exist_ok=True)

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        for batch in train_loader:
            rgb = batch["rgb"].to(device)
            depth = batch["depth"].to(device)
            valid = (depth > 1e-3) & (depth < 100.0) & torch.isfinite(depth)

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

        tr_loss = tr_loss_sum / max(len(train_loader), 1)
        train_losses.append(tr_loss)

        model.eval()
        va_loss_sum = 0.0
        metrics_acc = {"rmse": 0.0, "abs_rel": 0.0, "delta1": 0.0}
        last_vis = None

        with torch.no_grad():
            for batch in val_loader:
                rgb = batch["rgb"].to(device)
                depth = batch["depth"].to(device)
                valid = (depth > 1e-3) & (depth < 100.0) & torch.isfinite(depth)

                pred = model(rgb)
                if pred.ndim == 3:
                    pred = pred.unsqueeze(1)
                pred = F.interpolate(pred, size=depth.shape[-2:], mode="bilinear", align_corners=False)
                pred_depth = F.softplus(pred) + 1e-3

                v_loss = F.l1_loss(pred_depth[valid], depth[valid])
                va_loss_sum += v_loss.item()

                m = compute_metrics(pred_depth, depth)
                for k in metrics_acc:
                    metrics_acc[k] += m[k]

                if last_vis is None:
                    last_vis = (rgb, depth, pred_depth)

        va_loss = va_loss_sum / max(len(val_loader), 1)
        val_losses.append(va_loss)
        n_val = max(len(val_loader), 1)
        print(
            f"Epoch {ep}/{epochs} | Train Loss: {tr_loss:.4f} | Val L1: {va_loss:.4f} | "
            f"RMSE: {metrics_acc['rmse']/n_val:.3f} | AbsRel: {metrics_acc['abs_rel']/n_val:.3f} | "
            f"delta<1.25: {metrics_acc['delta1']/n_val:.3f}"
        )

        if last_vis is not None:
            save_qualitative_grid(last_vis[0], last_vis[1], last_vis[2], f"outputs/vis_ep{ep}.png")

    # 畫 Loss 曲線
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, epochs + 1), train_losses, marker="o", label="Train Loss")
    plt.plot(range(1, epochs + 1), val_losses, marker="s", label="Val L1 Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("MiDaS-Small Deterministic Baseline")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/loss_curve.png", dpi=150)
    plt.close()
    torch.save(model.state_dict(), "outputs/midas_small_baseline.pt")
    print("Saved outputs/loss_curve.png and outputs/midas_small_baseline.pt")


if __name__ == "__main__":
    main()