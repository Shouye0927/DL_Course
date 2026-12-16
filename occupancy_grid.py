"""由深度圖建立以相機為中心的 2D 局部佔用網格（俯視圖）。

座標約定
- 相機座標：x 向右、y 向下、z 向前（planar z-depth；資料集深度經檢驗較符合 planar）。
- 水平座標：以相機為原點、去除俯仰角後的 x（右）、height（上）、fwd（前）。

假設（資料集未提供相機參數，報告中需註明）
- FOV：Minecraft 預設垂直 70 度（可調）；原始解析度 480x854。
- 無側滾（Minecraft 相機不會 roll）。
- 俯仰角與地面高度由 GT 深度估計（實際 agent 可直接由遊戲取得俯仰角）。
"""
from dataclasses import dataclass
import numpy as np

ORIG_HW = (480, 854)


@dataclass
class GridConfig:
    x_range: tuple = (-10.0, 10.0)    # 左右範圍（方塊）
    fwd_range: tuple = (0.0, 20.0)    # 前方範圍（方塊）
    cell: float = 1.0                 # 格子大小（1 = 一個方塊）
    obstacle_band: tuple = (0.3, 2.0)  # 高於地面多少算障礙物（玩家身高 1.8）
    ground_tol: float = 0.3           # 與地面高度差在此內算地面（可通行）
    min_points: float = 2.0           # 一格內障礙物點（權重和）達此值才算佔用

    @property
    def shape(self):
        nz = int(round((self.fwd_range[1] - self.fwd_range[0]) / self.cell))
        nx = int(round((self.x_range[1] - self.x_range[0]) / self.cell))
        return nz, nx


def intrinsics(h, w, vfov_deg=70.0, orig_hw=ORIG_HW):
    """影像被縮放到 (h, w) 後的內參；原圖為 orig_hw，垂直 FOV 為 vfov_deg。"""
    f = (orig_hw[0] / 2) / np.tan(np.radians(vfov_deg) / 2)
    fx = f * w / orig_hw[1]
    fy = f * h / orig_hw[0]
    return fx, fy, (w - 1) / 2, (h - 1) / 2


def backproject(depth, K):
    """depth: [H, W] planar z -> (x, y, z)，各為 [H, W]。"""
    fx, fy, cx, cy = K
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w].astype(np.float64)
    z = depth.astype(np.float64)
    return (u - cx) / fx * z, (v - cy) / fy * z, z


def to_level(x, y, z, pitch_deg):
    """去除俯仰角（正值 = 往下看）：回傳 (x, height, fwd)。"""
    t = np.radians(pitch_deg)
    height = -y * np.cos(t) - z * np.sin(t)
    fwd = -y * np.sin(t) + z * np.cos(t)
    return x, height, fwd


def estimate_pitch_ground(x, y, z, valid, max_depth=20.0, bin_size=0.1,
                          min_frac=0.03, max_points=20000, seed=0):
    """搜尋使地面在高度直方圖上形成最尖峰的俯仰角。

    回傳 (pitch_deg, ground_height, reliable)。只考慮眼睛以下 0.5 以上的高度作為地面候選。
    reliable = 峰值點數占比 >= min_frac；畫面看不到地面時為 False。
    """
    m = valid & (z < max_depth)
    ys, zs = y[m], z[m]
    if ys.size < 100:
        return 0.0, -1.62, False
    if ys.size > max_points:
        idx = np.random.default_rng(seed).choice(ys.size, max_points, replace=False)
        ys, zs = ys[idx], zs[idx]
    edges = np.arange(-15.0, -0.5 + bin_size, bin_size)

    def peak(th):
        t = np.radians(th)
        h = -ys * np.cos(t) - zs * np.sin(t)
        counts, _ = np.histogram(h, bins=edges)
        k = int(counts.argmax())
        return counts[k], (edges[k] + edges[k + 1]) / 2, h

    best = max(((peak(th)[0], th) for th in np.arange(-80, 81, 1.0)))
    best = max(((peak(th)[0], th) for th in np.arange(best[1] - 1, best[1] + 1.01, 0.25)))
    count, center, h = peak(best[1])
    near = np.abs(h - center) < 0.15
    ground = float(np.median(h[near])) if near.any() else float(center)
    return float(best[1]), ground, bool(count / ys.size >= min_frac)


def cell_index(x, fwd, cfg):
    """回傳 (in_range, iz, ix)。iz = 0 為最靠近相機的一列。"""
    nz, nx = cfg.shape
    ix = np.floor((x - cfg.x_range[0]) / cfg.cell).astype(np.int64)
    iz = np.floor((fwd - cfg.fwd_range[0]) / cfg.cell).astype(np.int64)
    ok = (ix >= 0) & (ix < nx) & (iz >= 0) & (iz < nz)
    return ok, iz, ix


def classify_points(height, ground_h, cfg):
    rel = height - ground_h
    obstacle = (rel > cfg.obstacle_band[0]) & (rel < cfg.obstacle_band[1])
    ground = np.abs(rel) <= cfg.ground_tol
    return obstacle, ground


def accumulate(iz, ix, weights, cfg):
    grid = np.zeros(cfg.shape, dtype=np.float64)
    np.add.at(grid, (iz, ix), weights)
    return grid


def gt_grid(depth, valid, K, cfg):
    """由 GT 深度建立標準答案。回傳 dict 或 None（看不到地面時無法估計俯仰角）。"""
    x, y, z = backproject(depth, K)
    pitch, ground_h, reliable = estimate_pitch_ground(x, y, z, valid)
    if not reliable:
        return None
    xl, hl, fl = to_level(x[valid], y[valid], z[valid], pitch)
    ok, iz, ix = cell_index(xl, fl, cfg)
    obstacle, ground = classify_points(hl, ground_h, cfg)
    occ = accumulate(iz[ok & obstacle], ix[ok & obstacle], np.ones((ok & obstacle).sum()), cfg)
    free = accumulate(iz[ok & ground], ix[ok & ground], np.ones((ok & ground).sum()), cfg)
    occupied = occ >= cfg.min_points
    known = occupied | (free >= cfg.min_points)
    return {"pitch": pitch, "ground_h": ground_h, "occupied": occupied, "known": known}


def pred_obstacle_points(depth, K, pitch, ground_h, cfg):
    """預測深度的所有像素（推論時沒有 GT 可遮天空）-> 落在網格內的障礙物點。

    回傳 (iz, ix, pixel_mask)：pixel_mask 為 [H, W] 布林，標示哪些像素成為障礙物點，
    供呼叫端取出對應的不確定度作為權重。
    """
    x, y, z = backproject(depth, K)
    xl, hl, fl = to_level(x, y, z, pitch)
    ok, iz, ix = cell_index(xl, fl, cfg)
    obstacle, _ = classify_points(hl, ground_h, cfg)
    mask = ok & obstacle
    return iz[mask], ix[mask], mask


def confusion(pred_occupied, gt_occupied, known):
    p, g = pred_occupied[known], gt_occupied[known]
    return {
        "tp": int((p & g).sum()), "fp": int((p & ~g).sum()),
        "fn": int((~p & g).sum()), "tn": int((~p & ~g).sum()),
    }


def scores(c):
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "iou": iou, **c}
