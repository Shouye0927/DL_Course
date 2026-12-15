import math
import torch
import torch.nn as nn

# legacy：MiDaS_small 原樣（預訓練的 disparity 頭，結尾 Conv2d(32->1) -> ReLU）。
#   舊版 train_baseline.py 想替換最後一層，但 output_conv[-1] 是 Identity 而非 Conv2d，
#   所以替換從未生效；舊 checkpoint 皆屬此架構。
# metric：最後一層 Conv2d(32->1) 重新初始化、移除結尾 ReLU，直接回歸公制深度（再經 softplus）。
HEADS = ("metric", "legacy")


def _inverse_softplus(y):
    return math.log(math.expm1(y))


def build_midas_small(head="metric", pretrained=True, init_depth=5.0):
    """建立 MiDaS_small；head 見 HEADS。init_depth 為 metric 頭初始預測深度。"""
    if head not in HEADS:
        raise ValueError(f"head must be one of {HEADS}, got {head!r}")
    model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", pretrained=pretrained, trust_repo=True)
    if head == "metric":
        oc = model.scratch.output_conv
        idx = max(i for i, m in enumerate(oc) if isinstance(m, nn.Conv2d))
        old = oc[idx]
        new = nn.Conv2d(old.in_channels, 1, kernel_size=1)
        # 權重接近 0、bias 使 softplus(bias) = init_depth，訓練初期輸出穩定
        nn.init.normal_(new.weight, std=1e-3)
        nn.init.constant_(new.bias, _inverse_softplus(init_depth))
        oc[idx] = new
        for j in range(idx + 1, len(oc)):
            oc[j] = nn.Identity()  # 移除 ReLU，避免負值像素梯度消失
    return model


def save_checkpoint(model, path, head):
    torch.save({"head": head, "state_dict": model.state_dict()}, path)


def load_checkpoint(path, map_location="cpu"):
    """回傳 (model, head)。相容舊格式（純 state_dict，視為 legacy 頭）。"""
    obj = torch.load(path, map_location=map_location, weights_only=True)
    if isinstance(obj, dict) and "state_dict" in obj and "head" in obj:
        head, state_dict = obj["head"], obj["state_dict"]
    else:
        head, state_dict = "legacy", obj
    model = build_midas_small(head=head, pretrained=False)
    model.load_state_dict(state_dict)
    return model, head
