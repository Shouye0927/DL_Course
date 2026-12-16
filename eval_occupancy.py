"""比較由 GT / baseline / NIG 預測深度建立的 2D 佔用網格，評估不確定度加權對建圖的幫助。

流程
1. GT 深度 -> 俯仰角、地面高度 -> 標準答案網格（只評估 GT 看得到的格子）。
2. 預測深度（全部像素，推論時沒有 GT 可遮天空）用同一俯仰角與地面高度投影：
   - baseline：metric 頭，每點權重 1。
   - NIG (unweighted)：gamma 深度，每點權重 1。
   - NIG (weighted)：每點權重 exp(-sigma^2 / tau)，sigma^2 = aleatoric + epistemic。
3. tau 在訓練 / 驗證都沒用過的影像（pairs[2000:]）上依 F1 選定，再在驗證集上報告。
"""
import argparse
import json
import os
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from test_loader import build_pairs, MinecraftDepthDataset
from train_baseline import set_seed
from depth_masks import valid_mask
from midas_model import load_checkpoint
from evidential import forward_nig, uncertainties
from occupancy_grid import (GridConfig, intrinsics, gt_grid, pred_obstacle_points,
                            accumulate, confusion, scores)

TAUS = {
    "total": [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0],
    "relative": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
}


def predict_baseline(model, rgb, size):
    p = model(rgb)
    if p.ndim == 3:
        p = p.unsqueeze(1)
    return F.softplus(F.interpolate(p, size=size, mode="bilinear", align_corners=False)) + 1e-3


def collect(pairs, base_model, nig_model, K, cfg, device, keep_vis=0):
    """逐張影像建立 GT 網格與預測障礙物點。回傳 list（看不到地面的影像略過）。"""
    loader = DataLoader(MinecraftDepthDataset(pairs, img_size=(256, 256)), batch_size=8, shuffle=False)
    items = []
    with torch.no_grad():
        for batch in loader:
            rgb = batch["rgb"].to(device)
            depth = batch["depth"]
            size = depth.shape[-2:]
            base = predict_baseline(base_model, rgb, size).cpu()
            gamma, nu, alpha, beta = forward_nig(nig_model, rgb, size)
            alea, epi = uncertainties(nu, alpha, beta)
            gamma, var = gamma.cpu(), (alea + epi).cpu()
            valid = valid_mask(depth, exclude_sky=True)
            for i in range(depth.shape[0]):
                g = gt_grid(depth[i, 0].numpy(), valid[i, 0].numpy(), K, cfg)
                if g is None:
                    continue
                bz, bx, _ = pred_obstacle_points(base[i, 0].numpy(), K, g["pitch"], g["ground_h"], cfg)
                nz, nx, nmask = pred_obstacle_points(gamma[i, 0].numpy(), K, g["pitch"], g["ground_h"], cfg)
                item = {
                    "gt": g,
                    "base_grid": accumulate(bz, bx, np.ones(bz.size), cfg),
                    "nig_iz": nz, "nig_ix": nx,
                    "nig_var": var[i, 0].numpy()[nmask].astype(np.float64),
                    # 相對不確定度 (sigma / gamma)^2：去除「越遠越不確定」的距離效應
                    "nig_rel": (var[i, 0] / gamma[i, 0] ** 2).numpy()[nmask].astype(np.float64),
                }
                if len(items) < keep_vis:
                    item["rgb"] = batch["rgb"][i].permute(1, 2, 0).numpy()
                items.append(item)
    return items


WEIGHT_KEY = {"total": "nig_var", "relative": "nig_rel"}


def nig_grid(item, cfg, tau=None, weight="total"):
    u = item[WEIGHT_KEY[weight]]
    w = np.ones(u.size) if tau is None else np.exp(-u / tau)
    return accumulate(item["nig_iz"], item["nig_ix"], w, cfg)


def evaluate(items, grid_fn, cfg, near_rows):
    """grid_fn(item) -> score grid。回傳 overall / near / far 的分數。"""
    tot = {k: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for k in ("overall", "near", "far")}
    for it in items:
        pred = grid_fn(it) >= cfg.min_points
        gt, known = it["gt"]["occupied"], it["gt"]["known"]
        near = np.zeros_like(known)
        near[:near_rows] = True
        for name, mask in (("overall", known), ("near", known & near), ("far", known & ~near)):
            c = confusion(pred, gt, mask)
            for k in c:
                tot[name][k] += c[k]
    return {k: scores(v) for k, v in tot.items()}


def save_examples(items, cfg, taus, out_path, n=4):
    """TP 黑、FP 紅、FN 藍、可通行 白、GT 看不到 灰。"""
    items = [it for it in items if "rgb" in it][:n]
    cols = ["RGB", "GT", "Baseline", "NIG (unweighted)",
            f"NIG weighted total (tau={taus['total']:g})",
            f"NIG weighted relative (tau={taus['relative']:g})"]
    fig, axes = plt.subplots(len(items), 6, figsize=(20, 3.4 * len(items)))
    axes = np.atleast_2d(axes)
    ext = [cfg.x_range[0], cfg.x_range[1], cfg.fwd_range[0], cfg.fwd_range[1]]
    for r, it in enumerate(items):
        gt, known = it["gt"]["occupied"], it["gt"]["known"]
        preds = [None, gt, it["base_grid"] >= cfg.min_points,
                 nig_grid(it, cfg) >= cfg.min_points,
                 nig_grid(it, cfg, taus["total"], "total") >= cfg.min_points,
                 nig_grid(it, cfg, taus["relative"], "relative") >= cfg.min_points]
        axes[r, 0].imshow(it["rgb"])
        for c in range(1, 6):
            p = preds[c]
            img = np.full(gt.shape + (3,), 0.8)
            img[known] = 1.0
            img[known & p & gt] = 0.0
            img[known & p & ~gt] = (0.9, 0.1, 0.1)
            img[known & ~p & gt] = (0.1, 0.3, 0.9)
            axes[r, c].imshow(img, origin="lower", extent=ext)
            axes[r, c].plot(0, 0, "g^", ms=8)
        for c in range(6):
            axes[r, c].set_title(cols[c] if r == 0 else "", fontsize=9)
            axes[r, c].set_xticks([]) if c == 0 else None
            axes[r, c].set_yticks([]) if c == 0 else None
    fig.suptitle("Occupancy grid (black TP, red FP, blue FN, white free, gray unknown; green = camera)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close(fig)


def save_tau_curve(curves, base, taus, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, (kind, curve) in zip(axes, curves.items()):
        for m, style in (("f1", "o-"), ("precision", "s--"), ("recall", "^--")):
            ax.plot(TAUS[kind], [c[m] for c in curve], style, label=f"NIG weighted {m}")
            ax.axhline(base[m], ls=":", color=ax.lines[-1].get_color(), alpha=0.6)
        ax.axvline(taus[kind], color="gray", lw=0.8)
        ax.set_xscale("log")
        u = "sigma^2" if kind == "total" else "(sigma/gamma)^2"
        ax.set_xlabel(f"tau (weight = exp(-{u} / tau)); dotted = baseline")
        ax.set_ylabel("score (validation, overall)")
        ax.set_title(f"{kind} uncertainty")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args():
    ap = argparse.ArgumentParser(description="Evaluate occupancy grids from predicted depth")
    ap.add_argument("--baseline-ckpt", default="outputs/midas_small_baseline_skymask_metrichead.pt")
    ap.add_argument("--nig-ckpt", default="outputs/midas_small_nig_skymask.pt")
    ap.add_argument("--vfov", type=float, default=70.0, help="假設的垂直 FOV（度）")
    ap.add_argument("--cell", type=float, default=1.0)
    ap.add_argument("--subset", type=int, default=2000, help="需與訓練時的 --subset 相同")
    ap.add_argument("--tune-images", type=int, default=200, help="用來選 tau 的未使用影像數")
    ap.add_argument("--out-dir", default="outputs")
    return ap.parse_args()


def main():
    args = parse_args()
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    pairs = build_pairs()
    random.shuffle(pairs)
    val_pairs = pairs[:args.subset][int(0.8 * args.subset):]
    tune_pairs = pairs[args.subset:args.subset + args.tune_images]  # 訓練與驗證都沒用過

    base_model, bh = load_checkpoint(args.baseline_ckpt, map_location=device)
    nig_model, nh = load_checkpoint(args.nig_ckpt, map_location=device)
    if nh != "nig" or bh == "nig":
        raise SystemExit(f"Expected a non-NIG baseline and an NIG model, got {bh!r} and {nh!r}")
    base_model.to(device).eval()
    nig_model.to(device).eval()

    cfg = GridConfig(cell=args.cell)
    K = intrinsics(256, 256, args.vfov)
    near_rows = int(round(10.0 / cfg.cell))  # 前方 10 格內為 near

    tune = collect(tune_pairs, base_model, nig_model, K, cfg, device)
    val = collect(val_pairs, base_model, nig_model, K, cfg, device, keep_vis=4)
    print(f"Images with reliable ground estimate: tune {len(tune)}/{len(tune_pairs)}, "
          f"val {len(val)}/{len(val_pairs)}")

    taus, tune_f1, curves = {}, {}, {}
    results = {
        "baseline": evaluate(val, lambda it: it["base_grid"], cfg, near_rows),
        "nig_unweighted": evaluate(val, lambda it: nig_grid(it, cfg), cfg, near_rows),
    }
    for kind in WEIGHT_KEY:
        tune_f1[kind] = {
            t: evaluate(tune, lambda it, t=t: nig_grid(it, cfg, t, kind), cfg, near_rows)["overall"]["f1"]
            for t in TAUS[kind]
        }
        taus[kind] = max(tune_f1[kind], key=tune_f1[kind].get)
        print(f"Tune-set F1 by tau ({kind}):", {t: round(f, 4) for t, f in tune_f1[kind].items()},
              "-> tau* =", taus[kind])
        results[f"nig_weighted_{kind}"] = evaluate(
            val, lambda it: nig_grid(it, cfg, taus[kind], kind), cfg, near_rows)
        curves[kind] = [evaluate(val, lambda it, t=t: nig_grid(it, cfg, t, kind), cfg, near_rows)["overall"]
                        for t in TAUS[kind]]

    tag = f"vfov{int(args.vfov)}" + ("" if args.cell == 1.0 else f"_cell{args.cell:g}")
    os.makedirs(args.out_dir, exist_ok=True)
    summary = {
        "baseline_ckpt": args.baseline_ckpt, "nig_ckpt": args.nig_ckpt,
        "vfov": args.vfov, "grid": vars(cfg) | {"shape": cfg.shape},
        "val_images_used": len(val), "tune_images_used": len(tune),
        "tau_selected_on_tune_set": taus,
        "tune_f1_by_tau": {k: {str(t): f for t, f in v.items()} for k, v in tune_f1.items()},
        "validation": results,
        "validation_tau_curve": {k: {str(t): c for t, c in zip(TAUS[k], curves[k])} for k in curves},
    }
    out_json = os.path.join(args.out_dir, f"eval_occupancy_{tag}_metrics.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    save_examples(val, cfg, taus, os.path.join(args.out_dir, f"eval_occupancy_{tag}_examples.png"))
    save_tau_curve(curves, results["baseline"]["overall"], taus,
                   os.path.join(args.out_dir, f"eval_occupancy_{tag}_tau.png"))

    print(f"\n=== Validation occupancy (obstacle cells, GT-known cells only; tau = {taus}) ===")
    for name, res in results.items():
        for part in ("overall", "near", "far"):
            r = res[part]
            print(f"[{name:24s} {part:7s}] P={r['precision']:.3f} R={r['recall']:.3f} "
                  f"F1={r['f1']:.3f} IoU={r['iou']:.3f} (TP={r['tp']} FP={r['fp']} FN={r['fn']})")
    print(f"\nSaved {out_json} and plots to {args.out_dir}")


if __name__ == "__main__":
    main()
