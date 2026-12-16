"""MiDaS-Small + NIG 輸出頭的 Deep Evidential Regression 訓練。

資料切分、sky mask、學習率設定與 train_baseline.py（metric 頭）一致，預測深度取 gamma，
兩者指標可直接比較。
"""
import argparse
import os
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from test_loader import build_pairs, MinecraftDepthDataset
from depth_masks import valid_mask
from midas_model import build_midas_small, save_checkpoint
from evidential import forward_nig, evidential_loss, uncertainties
from train_baseline import set_seed, compute_metrics


def save_uncertainty_grid(rgb_b, gt_b, pred_b, epi_b, out_path, n=4):
    """RGB / GT / Pred (gamma) / Epistemic std。"""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    n = min(n, rgb_b.size(0))
    fig, axes = plt.subplots(n, 4, figsize=(14, 3.2 * n))
    if n == 1:
        axes = axes[None, :]
    for i in range(n):
        gt_img = gt_b[i, 0].cpu().numpy()
        vmax = max(float(np.percentile(gt_img, 99)), 1.0)
        panels = [
            (np.clip(rgb_b[i].permute(1, 2, 0).cpu().numpy(), 0, 1), "RGB", None, None),
            (gt_img, "GT Depth", "inferno", vmax),
            (pred_b[i, 0].cpu().numpy(), "Pred Depth (gamma)", "inferno", vmax),
            (np.sqrt(epi_b[i, 0].cpu().numpy()), "Epistemic std", "viridis", None),
        ]
        for j, (img, title, cmap, vm) in enumerate(panels):
            im = axes[i, j].imshow(img, cmap=cmap, vmin=0 if vm else None, vmax=vm)
            axes[i, j].set_title(title)
            axes[i, j].axis("off")
            if cmap is not None:
                plt.colorbar(im, ax=axes[i, j], fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args():
    ap = argparse.ArgumentParser(description="MiDaS-Small + NIG evidential training")
    ap.add_argument("--no-sky-mask", action="store_true", help="訓練 loss 不排除天空")
    ap.add_argument("--lam", type=float, default=0.01, help="evidence regularizer 權重 lambda")
    ap.add_argument("--l1", type=float, default=1.0,
                    help="額外的 L1(gamma, depth) 權重；NLL 對 gamma 的梯度會被變異數縮小，加上可穩定深度學習")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--subset", type=int, default=2000, help="使用的影像對數量（train/val 8:2）")
    ap.add_argument("--out-dir", default="outputs")
    return ap.parse_args()


def main():
    args = parse_args()
    use_sky_mask = not args.no_sky_mask
    suffix = "_skymask" if use_sky_mask else ""
    out_dir = args.out_dir

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print(f"Sky mask in training loss: {use_sky_mask} | lambda: {args.lam} | l1: {args.l1}")

    pairs = build_pairs()
    random.shuffle(pairs)
    subset_pairs = pairs[:args.subset]
    split_idx = int(0.8 * len(subset_pairs))
    train_pairs = subset_pairs[:split_idx]
    val_pairs = subset_pairs[split_idx:]

    img_size = (256, 256)
    train_loader = DataLoader(MinecraftDepthDataset(train_pairs, img_size=img_size),
                              batch_size=8, shuffle=True, num_workers=0)
    val_loader = DataLoader(MinecraftDepthDataset(val_pairs, img_size=img_size),
                            batch_size=8, shuffle=False, num_workers=0)

    model = build_midas_small(head="nig", pretrained=True)
    model.to(device)

    # 新初始化的輸出層用較大學習率，與 train_baseline.py 的 metric 頭相同
    head_params = list(model.scratch.output_conv.parameters())
    head_ids = {id(p) for p in head_params}
    base_params = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW(
        [{"params": base_params, "lr": 1e-4}, {"params": head_params, "lr": 1e-3}],
        weight_decay=1e-4,
    )

    epochs = args.epochs
    hist = {"train_loss": [], "val_nll": [], "val_l1": []}
    os.makedirs(out_dir, exist_ok=True)

    for ep in range(1, epochs + 1):
        model.train()
        tr_sum, n_tr = 0.0, 0
        for batch in train_loader:
            rgb = batch["rgb"].to(device)
            depth = batch["depth"].to(device)
            valid = valid_mask(depth, exclude_sky=use_sky_mask)
            if not valid.any():
                continue

            optimizer.zero_grad()
            gamma, nu, alpha, beta = forward_nig(model, rgb, depth.shape[-2:])
            loss, _, _ = evidential_loss(depth, gamma, nu, alpha, beta, valid, lam=args.lam)
            if args.l1 > 0:
                loss = loss + args.l1 * F.l1_loss(gamma[valid], depth[valid])
            if not torch.isfinite(loss):
                print("Warning: non-finite loss, batch skipped")
                continue
            loss.backward()
            optimizer.step()
            tr_sum += loss.item()
            n_tr += 1

        model.eval()
        va = {"nll": 0.0, "l1": 0.0, "rmse": 0.0, "abs_rel": 0.0, "delta1": 0.0, "alea": 0.0, "epi": 0.0}
        n_va = 0
        last_vis = None
        with torch.no_grad():
            for batch in val_loader:
                rgb = batch["rgb"].to(device)
                depth = batch["depth"].to(device)
                valid = valid_mask(depth, exclude_sky=True)  # 驗證一律排除天空
                if not valid.any():
                    continue
                gamma, nu, alpha, beta = forward_nig(model, rgb, depth.shape[-2:])
                _, nll, _ = evidential_loss(depth, gamma, nu, alpha, beta, valid, lam=args.lam)
                alea, epi = uncertainties(nu, alpha, beta)
                m = compute_metrics(gamma, depth, valid=valid)
                va["nll"] += nll.item()
                va["l1"] += F.l1_loss(gamma[valid], depth[valid]).item()
                # 用中位數：alpha 接近 1 時少數像素的變異數極大，平均會被拉爆
                va["alea"] += alea[valid].median().item()
                va["epi"] += epi[valid].median().item()
                for k in ("rmse", "abs_rel", "delta1"):
                    va[k] += m[k]
                n_va += 1
                if last_vis is None:
                    last_vis = (rgb, depth, gamma, epi)

        n_va = max(n_va, 1)
        va = {k: v / n_va for k, v in va.items()}
        hist["train_loss"].append(tr_sum / max(n_tr, 1))
        hist["val_nll"].append(va["nll"])
        hist["val_l1"].append(va["l1"])
        print(
            f"Epoch {ep}/{epochs} | Train Loss: {hist['train_loss'][-1]:.4f} | Val NLL: {va['nll']:.4f} | "
            f"Val L1 (non-sky): {va['l1']:.4f} | RMSE: {va['rmse']:.3f} | AbsRel: {va['abs_rel']:.3f} | "
            f"delta<1.25: {va['delta1']:.3f} | median aleatoric: {va['alea']:.3f} | median epistemic: {va['epi']:.3f}"
        )
        if last_vis is not None:
            save_uncertainty_grid(*last_vis, os.path.join(out_dir, f"vis_nig{suffix}_ep{ep}.png"))

    x = range(1, epochs + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(x, hist["train_loss"], marker="o", label="Train Loss (NLL + lambda*Reg)")
    axes[0].plot(x, hist["val_nll"], marker="s", label="Val NLL (non-sky)")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(x, hist["val_l1"], marker="s", color="tab:green", label="Val L1 (non-sky)")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    fig.suptitle(f"MiDaS-Small + NIG (sky mask: {use_sky_mask}, lambda: {args.lam}, l1: {args.l1})")
    plt.tight_layout()
    curve_path = os.path.join(out_dir, f"loss_curve_nig{suffix}.png")
    ckpt_path = os.path.join(out_dir, f"midas_small_nig{suffix}.pt")
    plt.savefig(curve_path, dpi=150)
    plt.close(fig)
    save_checkpoint(model, ckpt_path, "nig")
    print(f"Saved {curve_path} and {ckpt_path}")


if __name__ == "__main__":
    main()
