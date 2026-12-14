# Uncertainty-Aware Monocular Depth for Vision-Only Navigation in Minecraft

**CSE544 Final Project — Group 3**  
組員：Yu-An, Jian (`B124020023`)、Rong, Chen (`B124020030`)、Chih-Hung Fu (`B124020043`)

本專案旨在於 Minecraft 環境中實作具備不確定性量化（Uncertainty-Aware）的單目深度估計模型（`MiDaS-Small` + Evidential Deep Learning / NIG Head），並將預測深度與不確定度應用於下游 2D 佔用網格（Occupancy Grid）建圖。

---

## 1. 專案檔案結構

> 資料集（`mc_depth_raw/`、`mc_depth_extracted/`）、虛擬環境（`.venv/`）與訓練輸出（`outputs/`、`*.pt`）已列入 `.gitignore`，不會上傳至 GitHub，clone 後請依下方步驟在本機重建。

```text
.
├── check_env.py          # 檢查 PyTorch、CUDA 與 GPU VRAM 狀態
├── download_data.py      # 從 Hugging Face 下載並解壓 Minecraft-Depth-Images
├── check_extract.py      # 檢查解壓後的檔案數量與路徑格式
├── test_loader.py        # Dataset / DataLoader 定義與單批次讀取測試
├── train_baseline.py     # MiDaS-Small 確定性 Baseline 訓練腳本
├── eval_baseline.py      # 載入 baseline checkpoint 計算量化指標與誤差圖
├── requirements.txt      # 開發環境套件清單（含 cu128 鎖定版本，請先看第 2 節安裝說明）
└── .gitignore
```

---

## 2. 環境建置

建議使用 **Python 3.11** 建立獨立虛擬環境（不建議使用 3.14+，避免部分視覺套件相容性問題）。

### 2.1 建立並啟動虛擬環境

**Windows (PowerShell)：**
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(若 PowerShell 出現執行原則阻擋，可先執行 `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`)*

**macOS / Linux：**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 2.2 安裝套件

請先依自己電腦的 GPU / CUDA 環境安裝 `torch` 與 `torchvision`（參考 [PyTorch 官網](https://pytorch.org/get-started/locally/)）：

```bash
# 範例 1：NVIDIA RTX 50 系列（CUDA 12.8）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 範例 2：無 NVIDIA GPU（僅 CPU 測試）
# pip install torch torchvision
```

接著安裝本專案所需的資料處理、模型與視覺化套件（注意目前 `requirements.txt` 尚未包含 `timm`，請直接使用以下指令補齊）：

```bash
pip install timm huggingface_hub pillow numpy matplotlib tqdm
```

> 註：`requirements.txt` 為開發機（Windows + RTX 5050 `cu128`）匯出之參考版本清單，若你的顯卡或作業系統不同，請勿直接執行 `pip install -r requirements.txt`，改用上述兩步驟安裝即可。

### 2.3 驗證環境

```bash
python check_env.py
```
確認沒有 `ModuleNotFoundError`，且有獨顯的電腦顯示 `CUDA available: True`。

---

## 3. 快速上手流程（Baseline 復現）

### Step 1：下載並解壓資料集
資料集使用 Hugging Face 上的 `JulianBvW/Minecraft-Depth-Images`（壓縮檔約 `5.88 GB`，解壓後約需額外十幾 GB 硬碟空間）：

```bash
python download_data.py
```

下載與解壓完成後，可用以下指令檢查檔案（預期為 `24,000` 個檔案，分別位於 `mc_depth_extracted/data/screenshots/*.png` 與 `depth_labels/*.npy`）：

```bash
python check_extract.py
```

### Step 2：測試 DataLoader
確認 12,000 組 `(RGB, Depth)` 影像對都能正確配對與讀取：

```bash
python test_loader.py
```
預期輸出：
- `Total matched pairs: 12000`
- `RGB batch shape: torch.Size([8, 3, 256, 256])`
- `Depth batch shape: torch.Size([8, 1, 256, 256])`
- `Has NaN in depth: False`

### Step 3：訓練確定性 Baseline
目前 `train_baseline.py` 先使用 `2,000` 筆子集（`seed=42`，1,600 訓練 / 400 驗證、`256x256`、`5 epochs`）微調單通道輸出的 `MiDaS_small`：

```bash
python train_baseline.py
```
- 首次執行時，`torch.hub` 會詢問是否信任 `intel-isl/MiDaS` 倉庫，輸入 `y` 並按 Enter 即可繼續下載骨幹程式碼與預訓練權重 `midas_v21_small_256.pt`。
- 訓練完成後會在 `outputs/` 產生：
  - `outputs/midas_small_baseline.pt`（模型權重）
  - `outputs/loss_curve.png`（訓練／驗證 Loss 曲線）
  - `outputs/vis_ep1.png` ～ `outputs/vis_ep5.png`（各 Epoch 預測深度對照圖）

### Step 4：評估驗證集指標與誤差圖
載入訓練好的 `outputs/midas_small_baseline.pt`，在相同的 400 筆驗證集上計算整體與分距離區間指標：

```bash
python eval_baseline.py
```
輸出檔案：
- `outputs/eval_baseline_metrics.json`（完整量化指標）
- `outputs/eval_baseline_error.png`（RGB / GT Depth / Pred Depth / Abs Error 視覺化）

---

## 4. 目前 Baseline 參考基準（Epoch 5）

於 400 張驗證圖（`256x256`、26.05M 有效像素 `1e-3 < d < 100.0`）上的參考結果：

- **Batch 平均指標**：`Val L1 = 4.4085` | `RMSE = 9.411` | `AbsRel = 0.860` | `delta<1.25 = 0.338`
- **全像素加權指標（Overall & 分距）**：

| 深度區間 | 有效像素 | MAE ↓ | RMSE ↓ | AbsRel ↓ | $\delta < 1.25$ ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Overall (`0–100`) | 26.05M | 4.408 | 9.708 | 0.857 | 0.339 |
| Near (`0–10`) | 18.38M | 1.945 | 4.602 | 1.085 | 0.281 |
| Mid (`10–40`) | 4.48M | 7.866 | 10.737 | 0.401 | 0.308 |
| Far (`40–100`) | 3.19M | 13.749 | 22.047 | 0.186 | 0.712 |

---

## 5. Git 協作規範與後續開發方向

### 協作注意事項
- **不要上傳大型檔案**：`mc_depth_raw/`、`mc_depth_extracted/`、`outputs/`、`*.pt` 與 `.venv/` 均已排除，請勿使用 `git add -f` 強制加入。
- **需要分享權重或結果圖時**：請透過雲端硬碟或聊天群組傳送 `.pt` 檔，並放到本機的 `outputs/` 資料夾即可直接跑 `eval_baseline.py`。
- **開發新實驗建議**：請保留 `train_baseline.py` 與 `eval_baseline.py` 可正常執行，新的架構（如 NIG 訓練腳本）建議另外開新檔（例如 `train_evidential.py`）或在新 branch 上開發。

### 待實作項目（對齊 Proposal）
1. **Baseline 強化**：擴大至全量 12,000 筆切分（train / val / test）、補上 ImageNet 輸入標準化與 Sky mask。
2. **不確定性量化**：將輸出頭改為 NIG 4 參數 $(\gamma, \nu, \alpha, \beta)$ 並實作 Evidential Loss，同時加入 MC Dropout 作為對照組。
3. **紋理與語意分析**：整合 `stemjara/minecraft-vanilla-frames` 與 Texture-aware regularization。
4. **下游導航建圖**：實作不確定度加權（$e^{-\sigma^2/\tau}$）的 2D 局部佔用網格（Occupancy Grid）與定量／定性比較。
