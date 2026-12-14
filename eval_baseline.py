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
    """Save RGB, GT depth, predicted depth, and absolute error map."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    n = min(n, rgb_b.size(0))
    fig, axes = plt.subplots(n, 4, figsize=(14, 3.2 * n))
    if n == 1:
        axes = axes[None, :]

    for i in range(n):
        rgb_img = rgb_b[i].permute(1, 2, 0).cpu().numpy()
        gt_img = gt_b[i, 0].cpu().numpy()
        pred_img = pred_b[i, 0].cpu().numpy()
        err_img = np.abs(pred_img - gt_img)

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
        axes[i, 3].set_title("Abs Error |Pred - GT|")
        axes[i, 3].axis("off")
        plt.colorbar(im3, ax=axes[i, 3], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def compute_global_stats(sum_l1, sum_sq, sum_abs_rel, sum_sq_rel, sum_log_sq, c_d1, c_d2, c_d3, count):
    """Aggregate global pixel-weighted depth metrics from running sums."""
    if count == 0:
        return {}
    return {
        "valid_pixels": int(count),
        "mae": sum_l1 / count,
        "rmse": float(np.sqrt(sum_sq / count)),
        "abs_rel": sum_abs_rel / count,
        "sq_rel": sum_sq_rel / count,
        "rmse_log": float(np.sqrt(sum_log_sq / count)),
        "delta1": c_d1 / count,
        "delta2": c_d2 / count,
        "delta3": c_d3 / count,
    }


def main():
    ckpt_path = "outputs/midas_small_baseline.pt"
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Recreate exact train/val split used in train_baseline.py
    pairs = build_pairs()
    random.shuffle(pairs)
    subset_pairs = pairs[:2000]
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

    # Batch-averaged metrics (matching train_baseline.py print format)
    va_l1_sum = 0.0
    batch_acc = {"rmse": 0.0, "abs_rel": 0.0, "delta1": 0.0}

    # Global pixel-weighted accumulators (overall + depth bands)
    bands = {
        "overall": (1e-3, 100.0),
        "near_0_10": (1e-3, 10.0),
        "mid_10_40": (10.0, 40.0),
        "far_40_100": (40.0, 100.0),
    }
    acc = {
        name: {
            "l1": 0.0,
            "sq": 0.0,
            "abs_rel": 0.0,
            "sq_rel": 0.0,
            "log_sq": 0.0,
            "d1": 0,
            "d2": 0,
            "d3": 0,
            "n": 0,
        }
        for name in bands
    }

    vis_sample = None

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

            va_l1_sum += F.l1_loss(pred_depth[valid], depth[valid]).item()
            m = compute_metrics(pred_depth, depth)
            for k in batch_acc:
                batch_acc[k] += m[k]

            for name, (d_min, d_max) in bands.items():
                mask = (depth > d_min) & (depth <= d_max) & torch.isfinite(depth) & torch.isfinite(pred_depth)
                if name == "overall":
                    mask = valid & torch.isfinite(pred_depth)
                p = pred_depth[mask]
                t = depth[mask]
                if p.numel() == 0:
                    continue
                diff = p - t
                ratio = torch.maximum(p / t, t / p)
                acc[name]["l1"] += torch.abs(diff).sum().item()
                acc[name]["sq"] += (diff ** 2).sum().item()
                acc[name]["abs_rel"] += (torch.abs(diff) / t).sum().item()
                acc[name]["sq_rel"] += ((diff ** 2) / t).sum().item()
                acc[name]["log_sq"] += ((torch.log(p) - torch.log(t)) ** 2).sum().item()
                acc[name]["d1"] += int((ratio < 1.25).sum().item())
                acc[name]["d2"] += int((ratio < 1.25 ** 2).sum().item())
                acc[name]["d3"] += int((ratio < 1.25 ** 3).sum().item())
                acc[name]["n"] += int(p.numel())

            if vis_sample is None:
                vis_sample = (rgb.cpu(), depth.cpu(), pred_depth.cpu())

    n_val = max(len(val_loader), 1)
    batch_avg = {
        "val_l1": va_l1_sum / n_val,
        "rmse": batch_acc["rmse"] / n_val,
        "abs_rel": batch_acc["abs_rel"] / n_val,
        "delta1": batch_acc["delta1"] / n_val,
    }

    global_results = {
        name: compute_global_stats(
            s["l1"], s["sq"], s["abs_rel"], s["sq_rel"], s["log_sq"],
            s["d1"], s["d2"], s["d3"], s["n"]
        )
        for name, s in acc.items()
    }

    summary = {
        "checkpoint": ckpt_path,
        "val_images": len(val_pairs),
        "img_size": [256, 256],
        "batch_averaged_metrics": batch_avg,
        "global_pixel_metrics": global_results,
    }

    os.makedirs("outputs", exist_ok=True)
    out_json = "outputs/eval_baseline_metrics.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if vis_sample is not None:
        save_error_visualization(vis_sample[0], vis_sample[1], vis_sample[2], "outputs/eval_baseline_error.png")

    print("\n=== Batch-Averaged Metrics (same definition as train_baseline.py) ===")
    print(
        f"Val L1: {batch_avg['val_l1']:.4f} | RMSE: {batch_avg['rmse']:.3f} | "
        f"AbsRel: {batch_avg['abs_rel']:.3f} | delta<1.25: {batch_avg['delta1']:.3f}"
    )

    print("\n=== Global Pixel-Weighted Metrics ===")
    for name, res in global_results.items():
        if not res:
            continue
        print(
            f"[{name:10s}] pixels={res['valid_pixels']:8d} | "
            f"MAE={res['mae']:.3f} | RMSE={res['rmse']:.3f} | "
            f"AbsRel={res['abs_rel']:.3f} | SqRel={res['sq_rel']:.3f} | "
            f"RMSE_log={res['rmse_log']:.3f} | "
            f"d1={res['delta1']:.3f} | d2={res['delta2']:.3f} | d3={res['delta3']:.3f}"
        )

    print(f"\nSaved metrics to {out_json} and error map to outputs/eval_baseline_error.png")


if __name__ == "__main__":
    main()
