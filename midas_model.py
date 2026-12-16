import math
import torch
import torch.nn as nn

# legacy：MiDaS_small 原樣（預訓練的 disparity 頭，結尾 Conv2d(32->1) -> ReLU）。
#   舊版 train_baseline.py 想替換最後一層，但 output_conv[-1] 是 Identity 而非 Conv2d，
#   所以替換從未生效；舊 checkpoint 皆屬此架構。
# metric：最後一層 Conv2d(32->1) 重新初始化、移除結尾 ReLU，直接回歸公制深度（再經 softplus）。
# nig：同 metric，但輸出 4 通道 (gamma, nu, alpha, beta) 的原始值，轉換見 evidential.py。
HEADS = ("metric", "legacy", "nig")


def _inverse_softplus(y):
    return math.log(math.expm1(y))


def build_midas_small(head="metric", pretrained=True, init_depth=5.0):
    """建立 MiDaS_small；head 見 HEADS。init_depth 為 metric / nig 頭初始預測深度。"""
    if head not in HEADS:
        raise ValueError(f"head must be one of {HEADS}, got {head!r}")
    model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", pretrained=pretrained, trust_repo=True)
    if head in ("metric", "nig"):
        oc = model.scratch.output_conv
        idx = max(i for i, m in enumerate(oc) if isinstance(m, nn.Conv2d))
        old = oc[idx]
        out_ch = 4 if head == "nig" else 1
        new = nn.Conv2d(old.in_channels, out_ch, kernel_size=1)
        # 權重接近 0、bias 決定初始輸出，訓練初期穩定
        nn.init.normal_(new.weight, std=1e-3)
        with torch.no_grad():
            if head == "metric":
                new.bias.fill_(_inverse_softplus(init_depth))
            else:
                # gamma = softplus(b) -> init_depth；nu = softplus(b) -> 1；
                # alpha = softplus(b) + 1 -> 2；beta = softplus(b) -> 10（初始 E[sigma^2] = beta/(alpha-1) = 10）
                new.bias.copy_(torch.tensor([
                    _inverse_softplus(init_depth),
                    _inverse_softplus(1.0),
                    _inverse_softplus(1.0),
                    _inverse_softplus(10.0),
                ]))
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
