"""評估 NIG checkpoint：深度指標（與 eval_baseline.py 相同定義）＋ 不確定度品質。

不確定度指標：
- NLL：非天空像素的 Student-t 負對數似然（越低越好）。
- Sparsification / AUSE：依不確定度由高到低移除像素，看剩餘誤差下降得多接近
  「依真實誤差排序」的 oracle。AUSE 越小越好；AURG = 隨機移除與之的面積差，> 0 代表不確定度有用。
- Spearman：不確定度與絕對誤差的等級相關。
- Sky：天空像素的不確定度是否高於非天空（AUROC，0.5 = 無法區分）。

不確定度種類：aleatoric、epistemic、total（兩者相加，皆為變異數）與 relative = sqrt(total) / gamma。
絕對不確定度隨距離變大，依它剔除會先移除 AbsRel 本來就低的遠處像素；評估 AbsRel 時 relative 較公平。
"""
import argparse
import json
import os
import random
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import torch
from torch.utils.data import DataLoader

from test_loader import build_pairs, MinecraftDepthDataset
from train_baseline import set_seed
from depth_masks import sky_mask, valid_mask
from midas_model import load_checkpoint
from evidential import forward_nig, nig_nll, uncertainties
from eval_baseline import new_acc, accumulate, compute_global_stats, print_group

UNC_KINDS = ("aleatoric", "epistemic", "total", "relative")
FRACTIONS = np.linspace(0.0, 0.99, 100)


def ranks(x):
    r = torch.empty_like(x)
    r[torch.argsort(x)] = torch.arange(x.numel(), dtype=x.dtype)
    return r


def spearman(a, b):
    ra, rb = ranks(a.double()), ranks(b.double())
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / torch.sqrt((ra ** 2).sum() * (rb ** 2).sum()))


def auroc(pos, neg):
    """P(score_pos > score_neg)，以 Mann-Whitney U 計算。"""
    scores = torch.cat([pos, neg]).double()
    r = ranks(scores) + 1
    n_pos, n_neg = pos.numel(), neg.numel()
    u = r[:n_pos].sum() - n_pos * (n_pos + 1) / 2
    return float(u / (n_pos * n_neg))


def sparsification(order_key, sq_err, rel_err):
    """依 order_key 由大到小移除 FRACTIONS 比例像素，回傳剩餘的 (RMSE, AbsRel) 曲線。"""
    idx = torch.argsort(order_key)  # 由小到大；保留前 k 個 = 移除不確定度最高的
    cs_sq = torch.cumsum(sq_err[idx].double(), 0)
    cs_rel = torch.cumsum(rel_err[idx].double(), 0)
    n = order_key.numel()
    ks = [max(int(round((1 - f) * n)), 1) for f in FRACTIONS]
    rmse = np.array([float(torch.sqrt(cs_sq[k - 1] / k)) for k in ks])
    absrel = np.array([float(cs_rel[k - 1] / k) for k in ks])
    return rmse, absrel


def save_uncertainty_visualization(rgb_b, gt_b, pred_b, alea_b, epi_b, out_path, n=4):
    """不確定度用 log 色階：數值跨好幾個數量級（天空、邊緣極大），線性色階會被極端值壓扁。"""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    n = min(n, rgb_b.size(0))
    fig, axes = plt.subplots(n, 6, figsize=(21, 3.2 * n))
    if n == 1:
        axes = axes[None, :]
    for i in range(n):
        gt = gt_b[i, 0].numpy()
        pred = pred_b[i, 0].numpy()
        sky = sky_mask(gt_b[i, 0]).numpy()
        err = np.abs(pred - gt)
        err[sky] = np.nan
        alea_std = np.sqrt(alea_b[i, 0].numpy())
        epi_std = np.sqrt(epi_b[i, 0].numpy())
        vmax = max(float(np.percentile(gt, 99)), 1.0)

        def log_norm(x):
            lo = max(float(np.percentile(x, 1)), 1e-3)
            return LogNorm(vmin=lo, vmax=max(float(x.max()), lo * 10))

        panels = [
            (np.clip(rgb_b[i].permute(1, 2, 0).numpy(), 0, 1), "RGB", None, {}),
            (gt, "GT Depth", "inferno", {"vmin": 0, "vmax": vmax}),
            (pred, "Pred Depth (gamma)", "inferno", {"vmin": 0, "vmax": vmax}),
            (err, "Abs Error (sky masked)", "magma", {}),
            (alea_std, "Aleatoric std (log)", "viridis", {"norm": log_norm(alea_std)}),
            (epi_std, "Epistemic std (log)", "viridis", {"norm": log_norm(epi_std)}),
        ]
        for j, (img, title, cmap, kw) in enumerate(panels):
            im = axes[i, j].imshow(img, cmap=cmap, **kw)
            axes[i, j].set_title(title)
            axes[i, j].axis("off")
            if cmap is not None:
                plt.colorbar(im, ax=axes[i, j], fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_sparsification_plot(curves, oracle, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for j, metric in enumerate(("rmse", "abs_rel")):
        ax = axes[j]
        ax.plot(FRACTIONS, oracle[metric], "k--", label="Oracle (true error)")
        for kind in UNC_KINDS:
            ax.plot(FRACTIONS, curves[kind][metric], label=kind)
        ax.axhline(oracle[metric][0], color="gray", lw=0.8, label="Random")
        ax.set_xlabel("Fraction of pixels removed (most uncertain first)")
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.suptitle("Sparsification curves (non-sky)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def summarize(x):
    return {"mean": float(x.mean()), "median": float(x.median())}


def parse_args():
    ap = argparse.ArgumentParser(description="Evaluate an NIG (evidential) checkpoint")
    ap.add_argument("--ckpt", default="outputs/midas_small_nig_skymask.pt")
    ap.add_argument("--subset", type=int, default=2000, help="需與訓練時的 --subset 相同")
    ap.add_argument("--sample-frac", type=float, default=0.1,
                    help="AUSE / Spearman / AUROC 使用的像素抽樣比例（控制記憶體）")
    ap.add_argument("--border", type=int, default=0,
                    help="排除影像四邊各 N 個像素（256x256 解析度下），檢查卷積邊界效應；> 0 時輸出檔名加 _border<N>")
    ap.add_argument("--out-dir", default="outputs")
    return ap.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")
    tag = os.path.splitext(os.path.basename(args.ckpt))[0].replace("midas_small_", "")
    if args.border > 0:
        tag += f"_border{args.border}"

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    pairs = build_pairs()
    random.shuffle(pairs)
    subset_pairs = pairs[:args.subset]
    val_pairs = subset_pairs[int(0.8 * len(subset_pairs)):]
    print(f"Validation samples: {len(val_pairs)}")
    val_loader = DataLoader(MinecraftDepthDataset(val_pairs, img_size=(256, 256)),
                            batch_size=8, shuffle=False, num_workers=0)

    model, head = load_checkpoint(args.ckpt, map_location=device)
    if head != "nig":
        raise SystemExit(f"Checkpoint head is {head!r}; use eval_baseline.py instead.")
    model.to(device)
    model.eval()

    acc = new_acc()
    nll_sum, nll_n = 0.0, 0
    gen = torch.Generator().manual_seed(0)
    samples = {k: [] for k in ("sq", "rel", "abs", *UNC_KINDS)}
    sky_unc = {k: [] for k in UNC_KINDS}
    vis = None

    with torch.no_grad():
        for batch in val_loader:
            rgb = batch["rgb"].to(device)
            depth = batch["depth"].to(device)
            gamma, nu, alpha, beta = forward_nig(model, rgb, depth.shape[-2:])
            alea, epi = uncertainties(nu, alpha, beta)
            total = alea + epi
            unc = {"aleatoric": alea, "epistemic": epi, "total": total,
                   "relative": torch.sqrt(total) / gamma}

            inner = torch.ones_like(depth, dtype=torch.bool)
            if args.border > 0:
                b = args.border
                inner[..., :b, :] = False
                inner[..., -b:, :] = False
                inner[..., :, :b] = False
                inner[..., :, -b:] = False
            non_sky = valid_mask(depth, exclude_sky=True) & torch.isfinite(gamma) & inner
            sky = valid_mask(depth, exclude_sky=False) & sky_mask(depth) & inner

            accumulate(acc, gamma, depth, non_sky)
            nll = nig_nll(depth, gamma, nu, alpha, beta)[non_sky]
            nll_sum += nll.sum().item()
            nll_n += nll.numel()

            keep = non_sky & (torch.rand(depth.shape, generator=gen).to(device) < args.sample_frac)
            p, t = gamma[keep], depth[keep]
            samples["sq"].append(((p - t) ** 2).cpu())
            samples["rel"].append(((p - t).abs() / t).cpu())
            samples["abs"].append((p - t).abs().cpu())
            for k in UNC_KINDS:
                samples[k].append(unc[k][keep].cpu())
            keep_sky = sky & (torch.rand(depth.shape, generator=gen).to(device) < args.sample_frac)
            for k in UNC_KINDS:
                sky_unc[k].append(unc[k][keep_sky].cpu())

            if vis is None:
                vis = (rgb.cpu(), depth.cpu(), gamma.cpu(), alea.cpu(), epi.cpu())

    depth_res = {b: compute_global_stats(s) for b, s in acc.items()}
    s = {k: torch.cat(v) for k, v in samples.items()}
    sky_s = {k: torch.cat(v) for k, v in sky_unc.items()}

    oracle_rmse, _ = sparsification(s["sq"], s["sq"], s["rel"])
    _, oracle_absrel = sparsification(s["rel"], s["sq"], s["rel"])
    oracle = {"rmse": oracle_rmse, "abs_rel": oracle_absrel}

    curves, unc_res = {}, {}
    for k in UNC_KINDS:
        rmse_c, absrel_c = sparsification(s[k], s["sq"], s["rel"])
        curves[k] = {"rmse": rmse_c, "abs_rel": absrel_c}
        res = {"spearman_vs_abs_error": spearman(s[k], s["abs"])}
        for m in ("rmse", "abs_rel"):
            res[f"ause_{m}"] = float(np.trapezoid(curves[k][m] - oracle[m], FRACTIONS))
            res[f"aurg_{m}"] = float(np.trapezoid(oracle[m][0] - curves[k][m], FRACTIONS))
        if sky_s[k].numel() > 0:
            res["sky"] = summarize(sky_s[k])
            res["non_sky"] = summarize(s[k])
            res["sky_vs_non_sky_auroc"] = auroc(sky_s[k], s[k])
        unc_res[k] = res

    summary = {
        "checkpoint": args.ckpt,
        "val_images": len(val_pairs),
        "sample_frac": args.sample_frac,
        "border_excluded_px": args.border,
        "sampled_non_sky_pixels": int(s["abs"].numel()),
        "nll_non_sky": nll_sum / max(nll_n, 1),
        "global_pixel_metrics_non_sky": depth_res,
        "uncertainty": unc_res,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    out_json = os.path.join(args.out_dir, f"eval_{tag}_metrics.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    save_sparsification_plot(curves, oracle, os.path.join(args.out_dir, f"eval_{tag}_sparsification.png"))
    if vis is not None:
        save_uncertainty_visualization(*vis, os.path.join(args.out_dir, f"eval_{tag}_uncertainty.png"))

    print_group("Global Pixel-Weighted Depth Metrics (gamma, non-sky)", depth_res)
    print(f"\nNLL (non-sky): {summary['nll_non_sky']:.4f}")
    print(f"\n=== Uncertainty quality ({summary['sampled_non_sky_pixels']} sampled non-sky pixels) ===")
    for k, r in unc_res.items():
        line = (f"[{k:9s}] Spearman={r['spearman_vs_abs_error']:.3f} | "
                f"AUSE_RMSE={r['ause_rmse']:.3f} AURG_RMSE={r['aurg_rmse']:.3f} | "
                f"AUSE_AbsRel={r['ause_abs_rel']:.4f} AURG_AbsRel={r['aurg_abs_rel']:.4f}")
        if "sky" in r:
            line += (f" | median sky={r['sky']['median']:.3f} vs non-sky={r['non_sky']['median']:.3f}"
                     f" | sky AUROC={r['sky_vs_non_sky_auroc']:.3f}")
        print(line)
    print(f"\nSaved {out_json}, sparsification and uncertainty plots to {args.out_dir}")


if __name__ == "__main__":
    main()
