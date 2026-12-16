from __future__ import annotations

import random

import torch
from torchvision import transforms
from torchvision.transforms import functional as TF


class RandomBorderErase:

    def __init__(self, p: float = 0.5, max_frac: float = 0.22, value: float = 0.5):
        self.p = p
        self.max_frac = max_frac
        self.value = value

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return img
        _, h, w = img.shape
        out = img.clone()
        n_rect = random.randint(1, 3)
        for _ in range(n_rect):
            side = random.choice(["top", "bottom", "left", "right"])
            if side in ["top", "bottom"]:
                rh = random.randint(4, max(5, int(h * self.max_frac)))
                rw = random.randint(max(8, int(w * 0.20)), w)
                x0 = random.randint(0, max(0, w - rw))
                y0 = 0 if side == "top" else h - rh
            else:
                rw = random.randint(4, max(5, int(w * self.max_frac)))
                rh = random.randint(max(8, int(h * 0.20)), h)
                x0 = 0 if side == "left" else w - rw
                y0 = random.randint(0, max(0, h - rh))
            noise = torch.empty((out.shape[0], rh, rw), dtype=out.dtype, device=out.device)
            noise.uniform_(self.value - 0.15, self.value + 0.15)
            out[:, y0:y0 + rh, x0:x0 + rw] = noise.clamp(0.0, 1.0)
        return out


class MildGaussianNoise:
    def __init__(self, p: float = 0.3, sigma: float = 0.015):
        self.p = p
        self.sigma = sigma

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return img
        return (img + torch.randn_like(img) * self.sigma).clamp(0.0, 1.0)


class TensorColorJitter:
    def __init__(self, brightness: float = 0.08, contrast: float = 0.08, p: float = 0.7):
        self.p = p
        self.jitter = transforms.ColorJitter(brightness=brightness, contrast=contrast)

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return img
        pil = TF.to_pil_image(img)
        return TF.to_tensor(self.jitter(pil))


def build_train_transforms(image_size: int, use_grayscale: bool = False):
    ops = []
    if use_grayscale:
        ops.append(transforms.Grayscale(num_output_channels=3))
    ops.extend([
        transforms.Resize((image_size, image_size)),
        transforms.RandomResizedCrop(image_size, scale=(0.86, 1.0), ratio=(0.94, 1.06)),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.8))], p=0.15),
        transforms.ToTensor(),
        TensorColorJitter(brightness=0.08, contrast=0.08, p=0.7),
        MildGaussianNoise(p=0.25, sigma=0.012),
        RandomBorderErase(p=0.55, max_frac=0.20, value=0.5),
    ])
    return transforms.Compose(ops)


def build_test_transforms(image_size: int, use_grayscale: bool = False):
    ops = []
    if use_grayscale:
        ops.append(transforms.Grayscale(num_output_channels=3))
    ops.extend([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])
    return transforms.Compose(ops)
