import argparse
import json
import os
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from test_loader import build_pairs, MinecraftDepthDataset
from train_baseline import set_seed, compute_metrics
from depth_masks import sky_mask, valid_mask


def build_midas_small_1ch():
    """Rebuild the 1-channel MiDaS_small architecture matching train_baseline.py."""
    model = torch.hub.load(
        "intel-isl/MiDaS",
        "MiDaS_small",
        pretrained=False,
        trust_repo=True,
    )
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
    return model


def save_error_visualization(rgb_b, gt_b, pred_b, out_path="outputs/eval_baseline_error.png", n=4):
    """Save RGB, GT depth, predicted depth, and absolute error map (sky pixels left blank)."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    n = min(n, rgb_b.size(0))
    fig, axes = plt.subplots(n, 4, figsize=(14, 3.2 * n))
    if n == 1:
        axes = axes[None, :]

    for i in range(n):
        rgb_img = rgb_b[i].permute(1, 2, 0).cpu().numpy()
        gt_img = gt_b[i, 0].cpu().numpy()
        pred_img = pred_b[i, 0].cpu().numpy()
        sky = sky_mask(gt_b[i, 0]).cpu().numpy()
        err_img = np.abs(pred_img - gt_img)
        err_img[sky] = np.nan  # 天空不計入誤差，留白顯示

        vmax = max(float(np.percentile(gt_img, 99)), 1.0)

        axes[i, 0].imshow(np.clip(rgb_img, 0, 1))
        axes[i, 0].set_title("RGB")
        axes[i, 0].axis("off")

        im1 = axes[i, 1].imshow(gt_img, cmap="inferno", vmin=0, vmax=vmax)
        axes[i, 1].set_title("GT Depth")
        axes[i, 1].axis("off")
        plt.colorbar(im1, ax=axes[i, 1], fraction=0.046, pad=0.04)

        im2 = axes[i, 2].imshow(pred_img, cmap="inferno", vmin=0, vmax=vmax)
        axes[i, 2].set_title("Pred Depth")
        axes[i, 2].axis("off")
        plt.colorbar(im2, ax=axes[i, 2], fraction=0.046, pad=0.04)

        im3 = axes[i, 3].imshow(err_img, cmap="magma")
        axes[i, 3].set_title("Abs Error (sky masked)")
        axes[i, 3].axis("off")
        plt.colorbar(im3, ax=axes[i, 3], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


BANDS = {
    "overall": (0.0, float("inf")),
    "near_0_10": (0.0, 10.0),
    "mid_10_40": (10.0, 40.0),
    "far_40_100": (40.0, float("inf")),
}
STAT_KEYS = ("l1", "sq", "abs_rel", "sq_rel", "log_sq", "d1", "d2", "d3", "n")


def new_acc():
    return {band: {k: 0.0 for k in STAT_KEYS} for band in BANDS}


def accumulate(acc, pred, depth, base_mask):
    """Add pixel-level sums for every depth band within base_mask."""
    for band, (lo, hi) in BANDS.items():
        mask = base_mask & (depth > lo) & (depth <= hi)
        p = pred[mask]
        t = depth[mask]
        if p.numel() == 0:
            continue
        diff = p - t
        ratio = torch.maximum(p / t, t / p)
        s = acc[band]
        s["l1"] += torch.abs(diff).sum().item()
        s["sq"] += (diff ** 2).sum().item()
        s["abs_rel"] += (torch.abs(diff) / t).sum().item()
        s["sq_rel"] += ((diff ** 2) / t).sum().item()
        s["log_sq"] += ((torch.log(p) - torch.log(t)) ** 2).sum().item()
        s["d1"] += (ratio < 1.25).sum().item()
        s["d2"] += (ratio < 1.25 ** 2).sum().item()
        s["d3"] += (ratio < 1.25 ** 3).sum().item()
        s["n"] += p.numel()


def compute_global_stats(s):
    """Aggregate global pixel-weighted depth metrics from running sums."""
    count = s["n"]
    if count == 0:
        return {}
    return {
        "valid_pixels": int(count),
        "mae": s["l1"] / count,
        "rmse": float(np.sqrt(s["sq"] / count)),
        "abs_rel": s["abs_rel"] / count,
        "sq_rel": s["sq_rel"] / count,
        "rmse_log": float(np.sqrt(s["log_sq"] / count)),
        "delta1": s["d1"] / count,
        "delta2": s["d2"] / count,
        "delta3": s["d3"] / count,
    }


def print_group(title, results):
    print(f"\n=== {title} ===")
    for name, res in results.items():
        if not res:
            continue
        print(
            f"[{name:10s}] pixels={res['valid_pixels']:8d} | "
            f"MAE={res['mae']:.3f} | RMSE={res['rmse']:.3f} | "
            f"AbsRel={res['abs_rel']:.3f} | SqRel={res['sq_rel']:.3f} | "
            f"RMSE_log={res['rmse_log']:.3f} | "
            f"d1={res['delta1']:.3f} | d2={res['delta2']:.3f} | d3={res['delta3']:.3f}"
        )


def parse_args():
    ap = argparse.ArgumentParser(description="Evaluate a MiDaS-Small baseline checkpoint")
    ap.add_argument("--ckpt", default="outputs/midas_small_baseline.pt")
    ap.add_argument("--subset", type=int, default=2000, help="需與訓練時的 --subset 相同")
    ap.add_argument("--out-dir", default="outputs")
    return ap.parse_args()


def main():
    args = parse_args()
    ckpt_path = args.ckpt
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    # midas_small_baseline.pt -> baseline、midas_small_baseline_skymask.pt -> baseline_skymask
    tag = os.path.splitext(os.path.basename(ckpt_path))[0].replace("midas_small_", "")

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Recreate exact train/val split used in train_baseline.py
    pairs = build_pairs()
    random.shuffle(pairs)
    subset_pairs = pairs[:args.subset]
    split_idx = int(0.8 * len(subset_pairs))
    val_pairs = subset_pairs[split_idx:]
    print(f"Validation samples: {len(val_pairs)} (from {len(subset_pairs)} subset / {len(pairs)} total)")

    val_ds = MinecraftDepthDataset(val_pairs, img_size=(256, 256))
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0)

    model = build_midas_small_1ch()
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # Batch-averaged metrics, non-sky (same definition as train_baseline.py prints)
    va_l1_sum = 0.0
    n_batches = 0
    batch_acc = {"rmse": 0.0, "abs_rel": 0.0, "delta1": 0.0}

    # Global pixel-weighted accumulators
    acc_non_sky = new_acc()   # 主要指標：排除天空
    acc_with_sky = new_acc()  # 舊定義（含天空），供與先前結果對照
    acc_sky = new_acc()       # 只算天空像素

    vis_sample = None

    with torch.no_grad():
        for batch in val_loader:
            rgb = batch["rgb"].to(device)
            depth = batch["depth"].to(device)

            pred = model(rgb)
            if pred.ndim == 3:
                pred = pred.unsqueeze(1)
            pred = F.interpolate(pred, size=depth.shape[-2:], mode="bilinear", align_corners=False)
            pred_depth = F.softplus(pred) + 1e-3

            finite = torch.isfinite(pred_depth)
            with_sky = valid_mask(depth, exclude_sky=False) & finite
            non_sky = valid_mask(depth, exclude_sky=True) & finite
            sky = with_sky & sky_mask(depth)

            if non_sky.any():
                va_l1_sum += F.l1_loss(pred_depth[non_sky], depth[non_sky]).item()
                m = compute_metrics(pred_depth, depth, valid=non_sky)
                for k in batch_acc:
                    batch_acc[k] += m[k]
                n_batches += 1

            accumulate(acc_non_sky, pred_depth, depth, non_sky)
            accumulate(acc_with_sky, pred_depth, depth, with_sky)
            accumulate(acc_sky, pred_depth, depth, sky)

            if vis_sample is None:
                vis_sample = (rgb.cpu(), depth.cpu(), pred_depth.cpu())

    n_b = max(n_batches, 1)
    batch_avg = {
        "val_l1": va_l1_sum / n_b,
        "rmse": batch_acc["rmse"] / n_b,
        "abs_rel": batch_acc["abs_rel"] / n_b,
        "delta1": batch_acc["delta1"] / n_b,
    }

    non_sky_res = {b: compute_global_stats(s) for b, s in acc_non_sky.items()}
    with_sky_res = {b: compute_global_stats(s) for b, s in acc_with_sky.items()}
    sky_res = compute_global_stats(acc_sky["overall"])
    n_with_sky = with_sky_res["overall"].get("valid_pixels", 0)
    sky_frac = sky_res.get("valid_pixels", 0) / n_with_sky if n_with_sky else 0.0

    summary = {
        "checkpoint": ckpt_path,
        "val_images": len(val_pairs),
        "img_size": [256, 256],
        "sky_pixel_fraction": sky_frac,
        "batch_averaged_metrics_non_sky": batch_avg,
        "global_pixel_metrics_non_sky": non_sky_res,
        "global_pixel_metrics_with_sky_legacy": with_sky_res,
        "sky_only_metrics": sky_res,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    out_json = os.path.join(args.out_dir, f"eval_{tag}_metrics.json")
    out_png = os.path.join(args.out_dir, f"eval_{tag}_error.png")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if vis_sample is not None:
        save_error_visualization(vis_sample[0], vis_sample[1], vis_sample[2], out_png)

    print("\n=== Batch-Averaged Metrics, non-sky (same definition as train_baseline.py) ===")
    print(
        f"Val L1: {batch_avg['val_l1']:.4f} | RMSE: {batch_avg['rmse']:.3f} | "
        f"AbsRel: {batch_avg['abs_rel']:.3f} | delta<1.25: {batch_avg['delta1']:.3f}"
    )
    print_group("Global Pixel-Weighted Metrics (non-sky, primary)", non_sky_res)
    print_group("Global Pixel-Weighted Metrics (with sky, legacy)", with_sky_res)
    print_group(f"Sky-only Metrics ({100 * sky_frac:.1f}% of valid pixels)", {"sky": sky_res})

    print(f"\nSaved metrics to {out_json} and error map to {out_png}")


if __name__ == "__main__":
    main()
