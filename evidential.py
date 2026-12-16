"""Deep Evidential Regression (Amini et al., NeurIPS 2020) 的 NIG 參數、損失與不確定度。

模型輸出 4 通道原始值 raw = [B, 4, H, W]，依序轉成：
    gamma > 0      預測深度（NIG 平均）
    nu    > 0      對平均的虛擬觀測數（evidence）
    alpha > 1      Inverse-Gamma 形狀參數
    beta  > 0      Inverse-Gamma 尺度參數
"""
import math
import torch
import torch.nn.functional as F

EPS = 1e-6


def nig_params(raw):
    """raw: [B, 4, H, W] -> (gamma, nu, alpha, beta)，每個 [B, 1, H, W]。"""
    g, n, a, b = torch.split(raw, 1, dim=1)
    gamma = F.softplus(g) + 1e-3  # 深度為正，與 baseline 的 softplus + 1e-3 一致
    nu = F.softplus(n) + EPS
    alpha = F.softplus(a) + 1.0 + EPS
    beta = F.softplus(b) + EPS
    return gamma, nu, alpha, beta


def nig_nll(y, gamma, nu, alpha, beta):
    """NIG 邊際似然（Student-t）的負對數，逐像素。"""
    omega = 2.0 * beta * (1.0 + nu)
    return (
        0.5 * torch.log(math.pi / nu)
        - alpha * torch.log(omega)
        + (alpha + 0.5) * torch.log(nu * (y - gamma) ** 2 + omega)
        + torch.lgamma(alpha)
        - torch.lgamma(alpha + 0.5)
    )


def nig_reg(y, gamma, nu, alpha):
    """Evidence regularizer：預測錯得越多，越懲罰高 evidence（2nu + alpha）。"""
    return torch.abs(y - gamma) * (2.0 * nu + alpha)


def evidential_loss(y, gamma, nu, alpha, beta, mask, lam=0.01):
    """回傳 (total, nll, reg)，皆為 mask 內像素平均。"""
    nll = nig_nll(y, gamma, nu, alpha, beta)[mask].mean()
    reg = nig_reg(y, gamma, nu, alpha)[mask].mean()
    return nll + lam * reg, nll, reg


def uncertainties(nu, alpha, beta):
    """回傳 (aleatoric, epistemic)，皆為變異數（深度單位的平方）。
    aleatoric = E[sigma^2] = beta / (alpha - 1)
    epistemic = Var[mu]    = beta / (nu * (alpha - 1))
    """
    aleatoric = beta / (alpha - 1.0)
    epistemic = beta / (nu * (alpha - 1.0))
    return aleatoric, epistemic


def forward_nig(model, rgb, size):
    """模型前向並上採樣到 size，回傳 (gamma, nu, alpha, beta)。先插值原始值再轉換，確保約束成立。"""
    raw = model(rgb)
    if raw.ndim == 3:
        raw = raw.unsqueeze(1)
    raw = F.interpolate(raw, size=size, mode="bilinear", align_corners=False)
    return nig_params(raw)
