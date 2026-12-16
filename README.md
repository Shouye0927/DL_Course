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
├── depth_masks.py        # 有效深度 / Sky mask 定義（天空 GT 深度固定為 90.5625）
├── midas_model.py        # MiDaS-Small 建構（metric / legacy / nig 輸出頭）與 checkpoint 存讀
├── train_baseline.py     # MiDaS-Small 確定性 Baseline 訓練腳本
├── eval_baseline.py      # 載入 baseline checkpoint 計算量化指標與誤差圖
├── evidential.py         # NIG 參數轉換、Evidential loss、aleatoric / epistemic 不確定度
├── train_evidential.py   # MiDaS-Small + NIG 頭的 Evidential 訓練腳本
├── eval_evidential.py    # NIG checkpoint 的深度指標與不確定度品質（NLL、AUSE、Spearman、Sky AUROC）
├── occupancy_grid.py     # 深度 -> 3D 點 -> 2D 局部佔用網格（俯仰角 / 地面由 GT 估計）
├── eval_occupancy.py     # 比較 GT / baseline / NIG（含不確定度加權）建出的佔用網格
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
- **Sky mask**：資料集的天空深度固定編碼為 `90.5625`（約占有效像素 9%，且在 `< 100` 範圍內）。預設訓練 loss 會排除天空；加上 `--no-sky-mask` 可還原舊行為。驗證指標一律排除天空。
- **輸出頭 `--head`**：預設 `metric`，將最後一層 `Conv2d(32→1)` 重新初始化（初始預測約 5）並移除結尾 ReLU，直接回歸公制深度；新輸出層學習率 `1e-3`，其餘 `1e-4`。`--head legacy` 為舊版原樣的 MiDaS disparity 頭（舊程式的換頭因 `output_conv[-1]` 是 `Identity` 而從未生效）。
- 其他參數：`--epochs`（預設 5）、`--subset`（預設 2000）、`--out-dir`（預設 `outputs`）。
- 訓練完成後會在 `outputs/` 產生（檔名後綴：sky mask 加 `_skymask`、metric 頭加 `_metrichead`；兩者皆關閉即為舊檔名）：
  - `outputs/midas_small_baseline_skymask_metrichead.pt`（模型權重，內含頭的類型，eval 會自動辨識）
  - `outputs/loss_curve_skymask_metrichead.png`（訓練／驗證 Loss 曲線）
  - `outputs/vis_skymask_metrichead_ep1.png` ～ `_ep5.png`（各 Epoch 預測深度對照圖）

### Step 4：評估驗證集指標與誤差圖
載入 checkpoint，在相同的 400 筆驗證集上計算整體與分距離區間指標：

```bash
python eval_baseline.py --ckpt outputs/midas_small_baseline_skymask_metrichead.pt
# 舊版 baseline：python eval_baseline.py（預設 --ckpt outputs/midas_small_baseline.pt，舊格式視為 legacy 頭）
```
輸出檔案（`<tag>` 為 checkpoint 檔名去掉 `midas_small_`，例如 `baseline_skymask_metrichead`）：
- `outputs/eval_<tag>_metrics.json`：主要指標 `global_pixel_metrics_non_sky`（排除天空），另附舊定義 `global_pixel_metrics_with_sky_legacy` 與 `sky_only_metrics` 供對照
- `outputs/eval_<tag>_error.png`（RGB / GT Depth / Pred Depth / Abs Error 視覺化，天空留白）

### Step 5：訓練與評估 NIG（Evidential）模型
輸出頭改為 4 通道 NIG 參數 $(\gamma, \nu, \alpha, \beta)$，預測深度取 $\gamma$；資料切分、sky mask 與學習率與 Step 3 的 metric 頭一致，指標可直接比較。

```bash
python train_evidential.py                  # 輸出 outputs/midas_small_nig_skymask.pt
python eval_evidential.py                   # 預設 --ckpt outputs/midas_small_nig_skymask.pt
```
- Loss = NIG NLL + `--lam`（預設 0.01）× evidence regularizer + `--l1`（預設 1.0）× L1(γ, depth)。純 NLL 對 γ 的梯度會被預測變異數縮小；小規模比較（400 張、3 epochs）中加上 L1 的深度與不確定度排序皆較好，`--l1 0` 可還原純 Evidential loss。
- 不確定度：aleatoric $= \beta/(\alpha-1)$、epistemic $= \beta/(\nu(\alpha-1))$（變異數，單位為深度平方）。
- `eval_evidential.py` 輸出 `outputs/eval_<tag>_metrics.json`、`_sparsification.png`（Sparsification 曲線）、`_uncertainty.png`（RGB / GT / Pred / Error / Aleatoric / Epistemic，不確定度為 log 色階）。
  - 不確定度種類另含 **relative** $= \sqrt{\text{total}}/\gamma$：絕對不確定度隨距離變大，依它剔除會先移除 AbsRel 本來就低的遠處像素，評估 AbsRel 時應看 relative。
  - `--border N`：排除影像四邊各 N 像素（檢查卷積邊界效應），輸出檔名加 `_border<N>`。
  - **AUSE** 越小越好；**AURG** > 0 代表依不確定度剔除像素優於隨機剔除。
  - **Sky AUROC**：天空像素的不確定度是否高於非天空（0.5 = 無法區分），用於評估不確定度能否在推論時取代 sky mask。
- 已知限制：不確定度尚未校準。完整訓練（2,000 張、5 epochs）後非天空像素的中位數合理（total 變異數 ≈ 1.35），但有極端長尾（少數像素 $\alpha \to 1$，平均值達 $10^6$ 量級），用於下游 $e^{-\sigma^2/\tau}$ 加權時需調整 $\tau$ 或另做校準。

### Step 6：2D 佔用網格（建圖）評估
```bash
python eval_occupancy.py            # 需要 Step 3 的 metric 頭與 Step 5 的 NIG checkpoint；--vfov 可改假設的 FOV
```
- 網格：相機前方 0–20、左右 ±10 方塊，每格 1 方塊；高於地面 0.3–2.0 的點算障礙物，地面 ±0.3 算可通行。只評估 GT 看得到的格子。
- 假設：planar 深度（以平面擬合檢驗，優於任何 FOV 的 radial 假設）、垂直 FOV 70°（資料集未提供，60° / 80° 結論相同）、無側滾；俯仰角與地面高度由 GT 深度估計，GT 與預測網格共用（實際 agent 可由遊戲取得）。
- 預測網格使用全部像素（推論時無 GT 可遮天空）。NIG 加權版每點權重 $e^{-u/\tau}$，$u$ 為 total 變異數或相對變異數 $(\sigma/\gamma)^2$；$\tau$ 在訓練 / 驗證皆未使用的 200 張影像上依 F1 選定。
- 輸出 `outputs/eval_occupancy_vfov<FOV>_metrics.json`、`_examples.png`（TP 黑、FP 紅、FN 藍）、`_tau.png`。

| 驗證集障礙物格（vfov 70°） | Precision | Recall | F1 | IoU |
| :--- | :---: | :---: | :---: | :---: |
| Baseline（metric 頭） | 0.776 | 0.698 | 0.735 | 0.581 |
| NIG 不加權 | 0.707 | 0.674 | 0.690 | 0.526 |
| NIG 加權（total，τ=1000） | 0.706 | 0.610 | 0.655 | 0.487 |
| NIG 加權（relative，τ=10） | 0.707 | 0.609 | 0.654 | 0.486 |

> 目前結果為**負面**：此建圖規則下不確定度加權沒有幫助（τ 皆選到搜尋上限，等同不加權；precision 不隨 τ 改變）。主要誤判來自平坦地面的高度被預測偏移而被當成障礙物，而模型在這些地方不確定度低；不確定度最高處反而是障礙物輪廓（深度斷層），加權會先刪掉真障礙物。


---

## 4. 目前 Baseline 參考基準（Epoch 5）

舊版 baseline（訓練時未排除天空）於 400 張驗證圖（`256x256`）上的全像素加權指標。**主要以排除天空的數字為準**；含天空的舊定義會因天空預測容易（固定 90.56）而高估遠距離表現：

| 深度區間 | 有效像素 | MAE ↓ | RMSE ↓ | AbsRel ↓ | $\delta < 1.25$ ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Overall（排除天空）** | 23.70M | 3.748 | 7.885 | 0.926 | 0.289 |
| Near (`0–10`) | 18.38M | 1.943 | 4.585 | 1.080 | 0.283 |
| Mid (`10–40`) | 4.48M | 7.916 | 10.756 | 0.402 | 0.299 |
| Far（`40–100`，排除天空） | 0.84M | 20.934 | 25.975 | 0.361 | 0.349 |
| *Overall（含天空，舊定義）* | 26.05M | 4.427 | 9.740 | 0.854 | 0.338 |
| *Far（含天空，舊定義）* | 3.19M | 13.842 | 22.169 | 0.187 | 0.708 |
| *Sky only* | 2.34M | 11.291 | 20.629 | 0.125 | 0.837 |

> 註：排除天空後，模型在天空像素上的輸出不受約束；推論時沒有 GT 可遮罩，下游 Occupancy Grid 需另行處理（例如以不確定度過濾或額外的 sky 預測），此點列為已知限制。

---

## 5. Git 協作規範與後續開發方向

### 協作注意事項
- **不要上傳大型檔案**：`mc_depth_raw/`、`mc_depth_extracted/`、`outputs/`、`*.pt` 與 `.venv/` 均已排除，請勿使用 `git add -f` 強制加入。
- **需要分享權重或結果圖時**：請透過雲端硬碟或聊天群組傳送 `.pt` 檔，並放到本機的 `outputs/` 資料夾即可直接跑 `eval_baseline.py`。
- **開發新實驗建議**：請保留 `train_baseline.py` 與 `eval_baseline.py` 可正常執行，新的架構（如 NIG 訓練腳本）建議另外開新檔（例如 `train_evidential.py`）或在新 branch 上開發。

### 待實作項目（對齊 Proposal）
1. **Baseline 強化**：擴大至全量 12,000 筆切分（train / val / test）、補上 ImageNet 輸入標準化（Sky mask 已完成）。
2. **不確定性量化**：NIG 4 參數頭與 Evidential Loss 已完成（`nig` branch）；待辦：MC Dropout 對照組、不確定度校準。
3. **紋理與語意分析**：整合 `stemjara/minecraft-vanilla-frames` 與 Texture-aware regularization。
4. **下游導航建圖**：單張影像的 2D 局部佔用網格與不確定度加權（$e^{-\sigma^2/\tau}$）已完成（`occupancy` branch），目前加權無幫助（見 Step 6）；待辦：以不確定度標記「未知格」的 risk–coverage 評估、地面高度誤差的處理。
