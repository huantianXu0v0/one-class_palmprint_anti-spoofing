from __future__ import annotations

import torch
import torch.nn as nn

class ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int | None = None):
        super().__init__()
        if p is None:
            p = k // 2
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class ResidualBlock(nn.Module):
    def __init__(self, ch: int, drop: float = 0.0):
        super().__init__()
        self.conv1 = ConvBNAct(ch, ch, 3, 1)
        self.conv2 = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(x)
        y = self.drop(y)
        y = self.conv2(y)
        return self.act(x + y)

class MultiScaleEncoder(nn.Module):

    def __init__(self, in_channels: int = 3, base_channels: int = 48, dropout: float = 0.0):
        super().__init__()
        b = base_channels
        self.stem = nn.Sequential(
            ConvBNAct(in_channels, b, 3, 2),
            ResidualBlock(b, dropout),
        )
        self.stage2 = nn.Sequential(
            ConvBNAct(b, b * 2, 3, 2),
            ResidualBlock(b * 2, dropout),
            ResidualBlock(b * 2, dropout),
        )
        self.stage3 = nn.Sequential(
            ConvBNAct(b * 2, b * 4, 3, 2),
            ResidualBlock(b * 4, dropout),
            ResidualBlock(b * 4, dropout),
        )
        self.stage4 = nn.Sequential(
            ConvBNAct(b * 4, b * 8, 3, 2),
            ResidualBlock(b * 8, dropout),
            ResidualBlock(b * 8, dropout),
        )
        self.out_channels = {
            "c1": b,
            "c2": b * 2,
            "c3": b * 4,
            "c4": b * 8,
        }
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        c1 = self.stem(x)
        c2 = self.stage2(c1)
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)
        return {"c1": c1, "c2": c2, "c3": c3, "c4": c4}
