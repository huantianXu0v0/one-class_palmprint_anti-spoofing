from __future__ import annotations

import random

import torch
import torch.nn.functional as F


def _depthwise_blur(x: torch.Tensor, k: int = 5) -> torch.Tensor:
    pad = k // 2
    kernel = torch.ones((x.shape[1], 1, k, k), device=x.device, dtype=x.dtype) / float(k * k)
    return F.conv2d(x, kernel, padding=pad, groups=x.shape[1])


def ink_spread_like(x: torch.Tensor) -> torch.Tensor:
    blur = _depthwise_blur(x, k=random.choice([3, 5]))
    strength = random.uniform(0.15, 0.45)
    return (x * (1.0 - strength) + blur * strength).clamp(0.0, 1.0)


def display_resample_like(x: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    scale = random.uniform(0.55, 0.85)
    small = F.interpolate(x, size=(max(8, int(h * scale)), max(8, int(w * scale))), mode="bilinear", align_corners=False)
    y = F.interpolate(small, size=(h, w), mode="nearest")
    if random.random() < 0.7:
        yy = torch.arange(h, device=x.device, dtype=x.dtype).view(1, 1, h, 1)
        xx = torch.arange(w, device=x.device, dtype=x.dtype).view(1, 1, 1, w)
        period = random.choice([4, 5, 6, 8])
        grid = ((torch.sin(xx * 6.28318 / period) + torch.sin(yy * 6.28318 / period)) * 0.5)
        y = (y + grid * random.uniform(0.005, 0.025)).clamp(0.0, 1.0)
    return y

def local_reflectance_shift(x: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    low = torch.rand((b, 1, max(2, h // 32), max(2, w // 32)), device=x.device, dtype=x.dtype)
    field = F.interpolate(low, size=(h, w), mode="bilinear", align_corners=False)
    field = (field - field.mean(dim=(-2, -1), keepdim=True))
    return (x * (1.0 + field * random.uniform(0.15, 0.35))).clamp(0.0, 1.0)

def paper_fiber_like(x: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    noise = torch.randn((b, 1, h, w), device=x.device, dtype=x.dtype)
    noise = _depthwise_blur(noise.repeat(1, c, 1, 1), k=3)
    return (x + noise * random.uniform(0.006, 0.025)).clamp(0.0, 1.0)

def fft_amplitude_mix(x: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    fft_x = torch.fft.fft2(x, dim=(-2, -1), norm="ortho")
    amp_x = torch.abs(fft_x)
    pha_x = torch.angle(fft_x)

    idx = torch.randperm(b, device=x.device)
    amp_b = amp_x[idx]

    alpha = torch.rand((b, 1, 1, 1), device=x.device, dtype=x.dtype)
    amp_mixed = alpha * amp_x + (1.0 - alpha) * amp_b

    complex_mixed = amp_mixed * torch.exp(1j * pha_x)
    x_mixed = torch.fft.ifft2(complex_mixed, dim=(-2, -1), norm="ortho")

    return torch.real(x_mixed).clamp(0.0, 1.0)

def mask_guided_pseudo_spoof(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    b, c, h, w = x.shape
    device = x.device
    dtype = x.dtype

    mask_low = torch.rand((b, 1, 5, 5), device=device, dtype=dtype)
    mask_low = (mask_low > 0.65).float()
    mask = F.interpolate(mask_low, size=(h, w), mode="bicubic", align_corners=False)
    mask = (mask > 0.5).float()

    noise_basis = x.clone()

    if random.random() < 0.5:
        noise_basis = fft_amplitude_mix(noise_basis)

    ops = [ink_spread_like, display_resample_like, local_reflectance_shift, paper_fiber_like]
    random.shuffle(ops)
    for op in ops[:random.randint(0, 2)]:
        noise_basis = op(noise_basis)

    x_pseudo = x * (1.0 - mask) + noise_basis * mask

    return x_pseudo.clamp(0.0, 1.0), mask
