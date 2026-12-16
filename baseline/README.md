# Formal Deterministic MiDaS-Small Baseline

本資料夾存放期末報告用之正式確定性 Baseline（純 `MiDaS_small` 骨幹、不含 NIG 不確定性頭或佔用網格）之訓練、評估腳本與輸出結果。

## 設計規格

- **資料集**：`JulianBvW/Minecraft-Depth-Images` 全量 `12,000` 組 RGB + Depth（`256×256`）
- **資料切分**：固定 `seed=42` 切分 `train / val / test = 9,600 / 1,200 / 1,200`（80% / 10% / 10%）
- **前處理**：套用與 `MiDaS_small` 預訓練一致的 ImageNet 標準化；訓練集加上隨機水平翻轉
- **天空遮罩**：依據 `depth_masks.py` 排除天空編碼值 `90.5625`
- **對照組與主線**：
  1. **Zero-Shot `MiDaS_small`**：完全未微調的原版預訓練模型（每張圖於非天空區域做最小平方法尺度平移對齊）
  2. **Fine-Tuned Deterministic `MiDaS_small`**：將最後一層投影為單通道公制深度（移除 ReLU + `softplus`）、`L1 + 0.1*MSE`、`AdamW + CosineAnnealingLR`、依驗證集挑出最佳權重於獨立 `test` set 評分

## 執行指令

```bash
python baseline/run_baseline.py
```

輸出結果位於 `baseline/outputs/`：
- `baseline_results.json`：完整訓練歷程、Zero-Shot 與 Fine-Tuned 在 1,200 張測試集之量化指標
- `loss_curve.png`：收斂曲線與驗證指標變化圖
- `test_comparison_grid.png`：RGB / GT / Zero-Shot / Fine-Tuned / 絕對誤差對照圖
- `midas_small_baseline_best.pt`：最佳驗證集權重

## NIG 不確定度模型（`run_nig.py`）

與上方 Baseline **共用同一套**資料切分、前處理、天空遮罩、優化器與排程（直接 import `run_baseline.py` 的 `FormalBaselineDataset`、`split_dataset`），差別只在：

- 輸出頭改為 4 通道 NIG 參數 $(\gamma, \nu, \alpha, \beta)$，深度點估計取 $\gamma$
- Loss = NIG NLL + 0.01 × evidence regularizer + 1.0 × L1(γ)，**一律以 float32 計算**（模型前向仍可用 AMP，避免 `lgamma` / `log` 在半精度下出現 NaN）
- 依驗證集 γ 的 non-sky L1 挑選最佳權重（與 Baseline 相同標準）
- test 額外輸出：NLL、不確定度與誤差的 Spearman、AUSE / AURG（絕對與相對不確定度）、天空 AUROC、不確定度熱圖

```bash
python baseline/run_nig.py                          # 全量 12,000 張、10 epochs
python baseline/run_nig.py --subset 200 --epochs 1  # 小量測試
python baseline/run_nig.py --resume                 # 斷線後從上一個 epoch 接續（--epochs / --subset 需相同）
```

Colab 使用 `baseline/run_nig_colab.ipynb`（輸出存到 Google Drive，斷線可續跑）。

輸出：`nig_results.json`（深度指標欄位與 `baseline_results.json` 的 `finetuned_test` 對齊，可直接比較）、`loss_curve_nig.png`、`test_sparsification_nig.png`、`test_uncertainty_grid_nig.png`、`midas_small_nig_best.pt`、`nig_train_state.pt`（續跑用）。
