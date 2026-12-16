from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
SOBEL_Y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)


def to_gray(x: torch.Tensor) -> torch.Tensor:
    if x.shape[1] == 1:
        return x
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    return 0.299 * r + 0.587 * g + 0.114 * b


def sobel_grad(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    gray = to_gray(x)
    kx = SOBEL_X.to(device=x.device, dtype=x.dtype)
    ky = SOBEL_Y.to(device=x.device, dtype=x.dtype)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    return gx, gy


def make_patch_mask(batch: int, height: int, width: int, patch_size: int, mask_ratio: float, device) -> torch.Tensor:
    gh = math.ceil(height / patch_size)
    gw = math.ceil(width / patch_size)
    noise = torch.rand(batch, 1, gh, gw, device=device)
    mask = (noise < mask_ratio).float()
    mask = F.interpolate(mask, size=(height, width), mode="nearest")
    return mask

def masked_reconstruction_loss(x: torch.Tensor, recon: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # L_rec (Eq. 7): L1 and gradient terms over mask M, x=X, recon=X_hat
    if mask.shape[-2:] != x.shape[-2:]:
        mask = F.interpolate(mask, size=x.shape[-2:], mode="nearest")
    denom = mask.mean().clamp_min(1e-6)
    l1 = (torch.abs(x - recon) * mask).mean() / denom
    gx, gy = sobel_grad(x)
    rgx, rgy = sobel_grad(recon)
    gmask = mask[:, :1]
    grad = ((torch.abs(gx - rgx) + torch.abs(gy - rgy)) * gmask).mean() / denom
    return l1, grad

def cross_scale_consistency_loss(pred_micro: torch.Tensor, micro_map: torch.Tensor, gate: Optional[torch.Tensor] = None) -> torch.Tensor:
    # L_cs (Eq. 8): w(p)*||A_hat_micro - sg(A_micro)||^2; gate G gives w(p)
    target = micro_map.detach()
    diff = (pred_micro - target).pow(2).mean(dim=1, keepdim=True)
    if gate is not None:
        g = F.interpolate(gate.detach(), size=diff.shape[-2:], mode="bilinear", align_corners=False)
        return (diff * (0.5 + g)).mean()
    return diff.mean()

def cross_scale_score(pred_micro: torch.Tensor, micro_map: torch.Tensor) -> torch.Tensor:
    return (pred_micro - micro_map).pow(2).mean(dim=(1, 2, 3))

class OneClassCenterLoss(nn.Module):
    # L_oc compactness (Eq. 11): lambda_c/N*sum||z_i-mu_z||^2; center=mu_z (EMA)
    def __init__(self, dim: int, momentum: float = 0.05, normalize: bool = True):
        super().__init__()
        self.momentum = momentum
        self.normalize = normalize
        self.register_buffer("center", torch.zeros(dim))
        self.register_buffer("initialized", torch.tensor(False))

    def _prep(self, z: torch.Tensor) -> torch.Tensor:
        if self.normalize:
            z = F.normalize(z, dim=1)
        return z

    @torch.no_grad()
    def update_center(self, z: torch.Tensor):
        z = self._prep(z.detach())
        batch_center = z.mean(dim=0)
        if not bool(self.initialized.item()):
            self.center.copy_(batch_center)
            self.initialized.fill_(True)
        else:
            self.center.mul_(1.0 - self.momentum).add_(batch_center * self.momentum)

    def forward(self, z: torch.Tensor, update: bool = True) -> torch.Tensor:
        zz = self._prep(z)
        if update:
            self.update_center(z)
        c = self.center.detach().view(1, -1)
        return (zz - c).pow(2).sum(dim=1).mean()

    def score(self, z: torch.Tensor) -> torch.Tensor:
        zz = self._prep(z)
        c = self.center.detach().view(1, -1)
        return (zz - c).pow(2).sum(dim=1)

def variance_regularizer(z: torch.Tensor, margin: float = 0.2) -> torch.Tensor:
    # L_oc variance (Eq. 11): lambda_v/D*sum max(0, m_v - sigma_d); margin=m_v
    z = F.normalize(z, dim=1)
    std = torch.sqrt(z.var(dim=0) + 1e-6)
    return F.relu(margin - std).mean()

def embedding_consistency_loss(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    # L_aug (Eq. 12): 1/N*sum||z_i - z_i'||^2 between two augmented views
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    return (z1 - z2).pow(2).sum(dim=1).mean()

def gate_border_regularizer(gate: torch.Tensor) -> torch.Tensor:
    # L_gate (Eq. 9): sum G(p)B(p) + lambda_s*(Mean(G)-rho)^2; rho=0.5
    b, _, h, w = gate.shape
    yy = torch.linspace(-1.0, 1.0, h, device=gate.device, dtype=gate.dtype).view(1, 1, h, 1)
    xx = torch.linspace(-1.0, 1.0, w, device=gate.device, dtype=gate.dtype).view(1, 1, 1, w)
    radius = torch.sqrt(xx * xx + yy * yy)

    border_weight = torch.clamp((radius - 0.55) / 0.45, 0.0, 1.0)
    loss_border = (gate * border_weight).mean()

    target_sparsity = torch.full((b,), 0.5, device=gate.device, dtype=gate.dtype)
    loss_sparsity = F.mse_loss(gate.mean(dim=(1, 2, 3)), target_sparsity)

    return loss_border + loss_sparsity * 2.0
