import torch

# Minecraft-Depth-Images 將天空編碼為固定的 far-plane 深度值（float16 的 90.5625），
# 且落在 MAX_DEPTH 之內，因此必須另外排除，否則天空會被當成一般的遠距離像素。
SKY_DEPTH = 90.5625
MIN_DEPTH = 1e-3
MAX_DEPTH = 100.0


def sky_mask(depth, sky_value=SKY_DEPTH, tol=1e-3):
    """True 表示該像素為天空。depth 需以 NEAREST 縮放，否則天空邊緣會混出中間值。"""
    return (depth - sky_value).abs() < tol


def valid_mask(depth, exclude_sky=True, min_depth=MIN_DEPTH, max_depth=MAX_DEPTH):
    """有效深度像素；exclude_sky=True 時一併排除天空。"""
    valid = (depth > min_depth) & (depth < max_depth) & torch.isfinite(depth)
    if exclude_sky:
        valid = valid & ~sky_mask(depth)
    return valid
