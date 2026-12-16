"""MiDaS-Small + NIG (Deep Evidential Regression) pipeline, aligned with baseline/run_baseline.py.

與正式確定性 Baseline 完全相同的部分（直接 import，確保公平比較）：
- 資料：全量 12,000 組、seed=42、train / val / test = 80% / 10% / 10%（split_dataset）
- 前處理：256x256、ImageNet 標準化、訓練集同步水平翻轉（FormalBaselineDataset）
- 遮罩：depth_masks.valid_mask（non-sky）訓練與評估
- 優化：AdamW（backbone 1e-4、head 1e-3、wd 1e-4）+ CosineAnnealingLR、clip_grad_norm_(1.0)、AMP
- 選模：依驗證集 non-sky L1（NIG 取 gamma）保存 best，最後在獨立 test split 評估

NIG 特有：
- 輸出頭 4 通道 (gamma, nu, alpha, beta)，見 midas_model.py / evidential.py
- Loss = NIG NLL + lam * evidence regularizer + l1 * L1(gamma)；為數值穩定，loss 一律以 float32 計算
  （模型前向可用 AMP，lgamma / log / 除法不在半精度下計算）
- test 額外輸出不確定度指標：NLL、Spearman、AUSE / AURG（絕對與相對不確定度）、Sky AUROC、熱圖

Colab 斷線時可用 --resume 從上一個 epoch 接續（每個 epoch 結束都會存訓練狀態）。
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
from torch.utils.data import DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
for p in (ROOT_DIR, SCRIPT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_baseline import FormalBaselineDataset, denormalize_rgb, split_dataset  # noqa: E402
from depth_masks import sky_mask, valid_mask  # noqa: E402
from eval_baseline import accumulate, compute_global_stats, new_acc, print_group  # noqa: E402
from eval_evidential import (  # noqa: E402
    FRACTIONS, UNC_KINDS, auroc, save_sparsification_plot, save_uncertainty_visualization,
    sparsification, spearman, summarize,
)
from evidential import evidential_loss, nig_nll, nig_params, uncertainties  # noqa: E402
from midas_model import build_midas_small, load_checkpoint, save_checkpoint  # noqa: E402
from test_loader import build_pairs  # noqa: E402
from train_baseline import compute_metrics, set_seed  # noqa: E402


def predict_nig(model, rgb, target_hw, amp_dtype=None):
    """前向（可 AMP）-> float32 上採樣 -> NIG 參數。先插值原始值再轉換，確保約束成立。"""
    with torch.amp.autocast("cuda", dtype=amp_dtype or torch.float16, enabled=amp_dtype is not None):
        raw = model(rgb)
    if raw.ndim == 3:
        raw = raw.unsqueeze(1)
    raw = F.interpolate(raw.float(), size=target_hw, mode="bilinear", align_corners=False)
    return nig_params(raw)


def evaluate_nig(model, loader, device, amp_dtype=None, uncertainty=False, sample_frac=0.05, seed=0):
    """深度指標（定義同 run_baseline.evaluate_model）；uncertainty=True 時另算不確定度品質。"""
    model.eval()
    l1_sum, nll_sum, nll_n, n_batches = 0.0, 0.0, 0, 0
    batch_acc = {"rmse": 0.0, "abs_rel": 0.0, "delta1": 0.0}
    acc_non_sky, acc_with_sky, acc_sky = new_acc(), new_acc(), new_acc()
    gen = torch.Generator().manual_seed(seed)
    samples = {k: [] for k in ("sq", "rel", "abs", *UNC_KINDS)}
    sky_unc = {k: [] for k in UNC_KINDS}
    vis = None

    with torch.no_grad():
        for batch in loader:
            rgb = batch["rgb"].to(device, non_blocking=True)
            depth = batch["depth"].to(device, non_blocking=True)
            gamma, nu, alpha, beta = predict_nig(model, rgb, depth.shape[-2:], amp_dtype)

            finite = torch.isfinite(gamma) & torch.isfinite(depth)
            with_sky = valid_mask(depth, exclude_sky=False) & finite
            non_sky = valid_mask(depth, exclude_sky=True) & finite
            sky = with_sky & sky_mask(depth)

            if non_sky.any():
                l1_sum += F.l1_loss(gamma[non_sky], depth[non_sky]).item()
                m = compute_metrics(gamma, depth, valid=non_sky)
                for k in batch_acc:
                    batch_acc[k] += m[k]
                nll = nig_nll(depth, gamma, nu, alpha, beta)[non_sky]
                nll_sum += nll.sum().item()
                nll_n += nll.numel()
                n_batches += 1

            accumulate(acc_non_sky, gamma, depth, non_sky)
            accumulate(acc_with_sky, gamma, depth, with_sky)
            accumulate(acc_sky, gamma, depth, sky)

            if uncertainty:
                alea, epi = uncertainties(nu, alpha, beta)
                total = alea + epi
                unc = {"aleatoric": alea, "epistemic": epi, "total": total, "relative": torch.sqrt(total) / gamma}
                keep = non_sky & (torch.rand(depth.shape, generator=gen).to(device) < sample_frac)
                p, t = gamma[keep], depth[keep]
                samples["sq"].append(((p - t) ** 2).cpu())
                samples["rel"].append(((p - t).abs() / t).cpu())
                samples["abs"].append((p - t).abs().cpu())
                for k in UNC_KINDS:
                    samples[k].append(unc[k][keep].cpu())
                keep_sky = sky & (torch.rand(depth.shape, generator=gen).to(device) < sample_frac)
                for k in UNC_KINDS:
                    sky_unc[k].append(unc[k][keep_sky].cpu())
                if vis is None:
                    vis = (denormalize_rgb(rgb).cpu(), depth.cpu(), gamma.cpu(), alea.cpu(), epi.cpu())

    n_b = max(n_batches, 1)
    out = {
        "batch_averaged_non_sky": {
            "val_l1": l1_sum / n_b,
            "rmse": batch_acc["rmse"] / n_b,
            "abs_rel": batch_acc["abs_rel"] / n_b,
            "delta1": batch_acc["delta1"] / n_b,
        },
        "nll_non_sky": nll_sum / max(nll_n, 1),
        "global_non_sky": {b: compute_global_stats(s) for b, s in acc_non_sky.items()},
        "global_with_sky_legacy": {b: compute_global_stats(s) for b, s in acc_with_sky.items()},
        "sky_only": compute_global_stats(acc_sky["overall"]),
    }
    if not uncertainty:
        return out, None, None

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
    out["uncertainty"] = unc_res
    out["sampled_non_sky_pixels"] = int(s["abs"].numel())
    return out, (curves, oracle), vis


def save_loss_curves(history, best_epoch, out_path):
    x = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].plot(x, history["train_loss"], marker="o", label="Train Loss (NLL + lam*Reg + l1*L1)")
    axes[0].plot(x, history["val_nll"], marker="s", label="Val NLL (non-sky)")
    axes[0].set_title("Training Loss & Validation NLL")
    axes[1].plot(x, history["val_l1"], marker="s", color="tab:green", label="Val L1 (gamma, non-sky)")
    axes[1].plot(x, history["val_rmse"], marker="o", color="tab:purple", label="Val RMSE")
    axes[1].set_title("Validation Error (Lower is Better)")
    axes[2].plot(x, history["val_abs_rel"], marker="o", color="tab:red", label="Val AbsRel")
    axes[2].plot(x, history["val_delta1"], marker="^", color="tab:blue", label="Val delta < 1.25")
    axes[2].set_title("Validation AbsRel / delta1")
    for ax in axes:
        ax.axvline(best_epoch, color="gray", linestyle="--", alpha=0.7)
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"MiDaS-Small + NIG Convergence (best epoch {best_epoch})", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def parse_args():
    ap = argparse.ArgumentParser(description="MiDaS-Small + NIG, aligned with run_baseline.py")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--subset", type=int, default=0, help="0 = full 12,000 dataset（小量測試用）")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--lam", type=float, default=0.01, help="evidence regularizer 權重")
    ap.add_argument("--l1", type=float, default=1.0, help="L1(gamma) 權重；0 = 純 Evidential loss")
    ap.add_argument("--no-amp", action="store_true", help="關閉 CUDA 混合精度")
    ap.add_argument("--sample-frac", type=float, default=0.05, help="test 不確定度指標的像素抽樣比例")
    ap.add_argument("--resume", action="store_true", help="從 out-dir 的 nig_train_state.pt 接續訓練")
    ap.add_argument("--log-every", type=int, default=50, help="每幾個 batch 印一次進度")
    ap.add_argument("--save-every-min", type=float, default=10.0, help="epoch 中途每隔幾分鐘存一次續跑狀態")
    ap.add_argument("--eval-only", action="store_true", help="跳過訓練，直接以 best checkpoint 評估 test")
    ap.add_argument("--out-dir", default=os.path.join(SCRIPT_DIR, "outputs"))
    return ap.parse_args()


def main():
    args = parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # Colab 的 !python 輸出不是終端機，避免進度被緩衝住看不到
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    amp_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if use_amp else None
    use_scaler = amp_dtype == torch.float16
    pin_mem = device.type == "cuda"

    # 與 run_baseline.py 完全相同的切分流程（set_seed -> build_pairs -> shuffle -> split）
    data_root = os.path.join(ROOT_DIR, "mc_depth_extracted", "data")
    pairs = build_pairs(data_root=data_root)
    random.shuffle(pairs)
    train_pairs, val_pairs, test_pairs = split_dataset(pairs, subset=args.subset, val_ratio=0.1, test_ratio=0.1)
    img_size = (args.img_size, args.img_size)
    print(f"Device: {device} | AMP: {use_amp} ({amp_dtype if use_amp else 'fp32'}) | NIG loss in fp32")
    print(f"Dataset split -> train: {len(train_pairs)}, val: {len(val_pairs)}, test: {len(test_pairs)}")
    print(f"Loss: NLL + {args.lam} * Reg + {args.l1} * L1(gamma)")

    def eval_loader(p):
        return DataLoader(FormalBaselineDataset(p, img_size=img_size, augment=False),
                          batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers, pin_memory=pin_mem)

    train_ds = FormalBaselineDataset(train_pairs, img_size=img_size, augment=True)
    val_loader = eval_loader(val_pairs)
    test_loader = eval_loader(test_pairs)
    n_batches = (len(train_ds) + args.batch_size - 1) // args.batch_size

    def epoch_order(ep):
        """每個 epoch 固定的洗牌順序，epoch 中途斷線時可從同一位置接續。"""
        return torch.randperm(len(train_ds), generator=torch.Generator().manual_seed(1000 + ep)).tolist()

    best_ckpt = os.path.join(out_dir, "midas_small_nig_best.pt")
    last_ckpt = os.path.join(out_dir, "midas_small_nig_last.pt")
    state_path = os.path.join(out_dir, "nig_train_state.pt")
    history = {k: [] for k in ("train_loss", "val_nll", "val_l1", "val_rmse", "val_abs_rel", "val_delta1")}
    best_val_l1, best_epoch, start_ep, total_min = float("inf"), 0, 1, 0.0
    partial = None  # epoch 中途的進度：{"epoch", "batches_done", "tr_sum", "n_tr", "n_skip", "stepped", "ep_minutes"}

    if not args.eval_only:
        model = build_midas_small(head="nig", pretrained=True).to(device)
        head_params = list(model.scratch.output_conv.parameters())
        head_ids = {id(p) for p in head_params}
        base_params = [p for p in model.parameters() if id(p) not in head_ids]
        optimizer = torch.optim.AdamW(
            [{"params": base_params, "lr": 1e-4}, {"params": head_params, "lr": 1e-3}], weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        if args.resume and os.path.exists(state_path):
            st = torch.load(state_path, map_location=device, weights_only=True)
            if st.get("epochs_total") not in (None, args.epochs) or st.get("subset", args.subset) != args.subset:
                raise SystemExit(
                    f"--resume 需使用與原本相同的 --epochs / --subset（原本為 {st.get('epochs_total')} / "
                    f"{st.get('subset')}），否則學習率排程與資料切分會不一致")
            model.load_state_dict(st["model"])
            optimizer.load_state_dict(st["optimizer"])
            scheduler.load_state_dict(st["scheduler"])
            scaler.load_state_dict(st["scaler"])
            history, best_val_l1, best_epoch = st["history"], st["best_val_l1"], st["best_epoch"]
            start_ep, total_min = st["epoch"] + 1, st["train_minutes"]
            partial = st.get("partial")
            where = (f"epoch {partial['epoch']} batch {partial['batches_done']}/{n_batches}"
                     if partial else f"end of epoch {st['epoch']}")
            print(f"Resumed from {where} (best epoch {best_epoch}, val L1 {best_val_l1:.4f})")
        elif args.resume:
            print(f"No state at {state_path}; training from scratch")

        def save_state(epochs_done, partial_state):
            # 先寫暫存檔再改名：斷線發生在寫檔途中時，舊的狀態檔仍完整
            tmp = state_path + ".tmp"
            torch.save({
                "epoch": epochs_done, "partial": partial_state,
                "epochs_total": args.epochs, "subset": args.subset,
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                "history": history, "best_val_l1": best_val_l1, "best_epoch": best_epoch,
                "train_minutes": total_min,
            }, tmp)
            os.replace(tmp, state_path)

        def train_step(batch):
            """回傳 (loss 值或 None, 是否真的更新了參數)。"""
            rgb = batch["rgb"].to(device, non_blocking=True)
            depth = batch["depth"].to(device, non_blocking=True)
            valid = valid_mask(depth, exclude_sky=True)
            if not valid.any():
                return None, False
            optimizer.zero_grad()
            gamma, nu, alpha, beta = predict_nig(model, rgb, depth.shape[-2:], amp_dtype)
            loss, _, _ = evidential_loss(depth, gamma, nu, alpha, beta, valid, lam=args.lam)
            if args.l1 > 0:
                loss = loss + args.l1 * F.l1_loss(gamma[valid], depth[valid])
            if not torch.isfinite(loss):
                return float("nan"), False
            if use_scaler:
                prev_scale = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                return loss.item(), scaler.get_scale() >= prev_scale
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            return loss.item(), True

        for ep in range(start_ep, args.epochs + 1):
            if partial and partial["epoch"] == ep:
                b0, tr_sum, n_tr = partial["batches_done"], partial["tr_sum"], partial["n_tr"]
                n_skip, stepped, prev_min = partial["n_skip"], partial["stepped"], partial["ep_minutes"]
            else:
                b0, tr_sum, n_tr, n_skip, stepped, prev_min = 0, 0.0, 0, 0, False, 0.0
            partial = None
            train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                                      sampler=epoch_order(ep)[b0 * args.batch_size:],
                                      num_workers=args.num_workers, pin_memory=pin_mem)
            ep_t0 = last_save = time.time()
            model.train()
            for i, batch in enumerate(train_loader, start=b0 + 1):  # i = 本 epoch 已完成的 batch 數
                loss_val, did_step = train_step(batch)
                if loss_val is not None and np.isfinite(loss_val):
                    tr_sum += loss_val
                    n_tr += 1
                elif loss_val is not None:
                    n_skip += 1
                stepped = stepped or did_step

                elapsed = (time.time() - ep_t0) / 60.0
                if i % args.log_every == 0:
                    eta = elapsed / (i - b0) * (n_batches - i)
                    print(f"  epoch {ep:02d} batch {i}/{n_batches} | avg loss {tr_sum / max(n_tr, 1):.4f} | "
                          f"{prev_min + elapsed:.1f} min, epoch ETA {eta:.1f} min")
                if (time.time() - last_save) / 60.0 >= args.save_every_min and i < n_batches:
                    save_state(ep - 1, {"epoch": ep, "batches_done": i, "tr_sum": tr_sum, "n_tr": n_tr,
                                        "n_skip": n_skip, "stepped": stepped, "ep_minutes": prev_min + elapsed})
                    last_save = time.time()
                    print(f"  (saved mid-epoch state at batch {i})")

            if stepped:
                scheduler.step()

            val, _, _ = evaluate_nig(model, val_loader, device, amp_dtype)
            vb = val["batch_averaged_non_sky"]
            history["train_loss"].append(tr_sum / max(n_tr, 1))
            history["val_nll"].append(val["nll_non_sky"])
            history["val_l1"].append(vb["val_l1"])
            history["val_rmse"].append(vb["rmse"])
            history["val_abs_rel"].append(vb["abs_rel"])
            history["val_delta1"].append(vb["delta1"])

            if vb["val_l1"] < best_val_l1:
                best_val_l1, best_epoch = vb["val_l1"], ep
                save_checkpoint(model, best_ckpt, "nig")

            ep_min = prev_min + (time.time() - ep_t0) / 60.0
            total_min += ep_min
            save_state(ep, None)
            print(
                f"Epoch {ep:02d}/{args.epochs} ({ep_min:.1f} min) | LR: {scheduler.get_last_lr()[0]:.2e} | "
                f"Train Loss: {history['train_loss'][-1]:.4f} | Val NLL: {val['nll_non_sky']:.4f} | "
                f"Val L1: {vb['val_l1']:.4f} | RMSE: {vb['rmse']:.3f} | AbsRel: {vb['abs_rel']:.3f} | "
                f"delta<1.25: {vb['delta1']:.3f}" + (f" | skipped non-finite: {n_skip}" if n_skip else "")
            )

        save_checkpoint(model, last_ckpt, "nig")
        save_loss_curves(history, best_epoch, os.path.join(out_dir, "loss_curve_nig.png"))
        del model

    # 以最佳驗證權重在獨立 test split 評估
    if not os.path.exists(best_ckpt):
        raise FileNotFoundError(f"Best checkpoint not found: {best_ckpt}")
    print(f"\nEvaluating best checkpoint (epoch {best_epoch or '?'}) on held-out test split...")
    best_model, head = load_checkpoint(best_ckpt, map_location=device)
    if head != "nig":
        raise SystemExit(f"{best_ckpt} is not an NIG checkpoint (head={head!r})")
    best_model.to(device)
    test, (curves, oracle), vis = evaluate_nig(
        best_model, test_loader, device, amp_dtype, uncertainty=True, sample_frac=args.sample_frac)

    save_sparsification_plot(curves, oracle, os.path.join(out_dir, "test_sparsification_nig.png"))
    save_uncertainty_visualization(*vis, os.path.join(out_dir, "test_uncertainty_grid_nig.png"))

    results = {
        "config": {
            "dataset": "JulianBvW/Minecraft-Depth-Images",
            "total_pairs": len(pairs),
            "split_counts": {"train": len(train_pairs), "val": len(val_pairs), "test": len(test_pairs)},
            "img_size": list(img_size),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "train_augmentation": "RandomHorizontalFlip(p=0.5)",
            "loss": f"NIG NLL + {args.lam} * evidence reg + {args.l1} * L1(gamma) (sky-masked, fp32)",
            "optimizer": "AdamW (backbone lr=1e-4, head lr=1e-3, wd=1e-4) + CosineAnnealingLR",
            "amp": str(amp_dtype) if use_amp else "fp32",
            "training_minutes": round(total_min, 2),
            "uncertainty_sample_frac": args.sample_frac,
        },
        "best_epoch": best_epoch,
        "best_val_l1": best_val_l1,
        "history": history,
        "nig_test": test,
    }
    json_path = os.path.join(out_dir, "nig_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print_group("NIG (gamma) Test Metrics (non-sky, primary)", test["global_non_sky"])
    print(f"\nTest NLL (non-sky): {test['nll_non_sky']:.4f}")
    print(f"=== Test uncertainty quality ({test['sampled_non_sky_pixels']} sampled non-sky pixels) ===")
    for k, r in test["uncertainty"].items():
        line = (f"[{k:9s}] Spearman={r['spearman_vs_abs_error']:.3f} | "
                f"AUSE_RMSE={r['ause_rmse']:.3f} AURG_RMSE={r['aurg_rmse']:.3f} | "
                f"AUSE_AbsRel={r['ause_abs_rel']:.4f} AURG_AbsRel={r['aurg_abs_rel']:.4f}")
        if "sky_vs_non_sky_auroc" in r:
            line += f" | sky AUROC={r['sky_vs_non_sky_auroc']:.3f}"
        print(line)
    print(f"\nOutputs saved to {out_dir}")


if __name__ == "__main__":
    main()
