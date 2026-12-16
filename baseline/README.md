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
