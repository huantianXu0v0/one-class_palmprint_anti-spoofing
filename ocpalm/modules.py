from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones import ConvBNAct, ResidualBlock

class SpatialReliabilityGate(nn.Module):

    def __init__(self, in_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            ConvBNAct(in_ch, max(16, in_ch // 2), 3, 1),
            nn.Conv2d(max(16, in_ch // 2), 1, 1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(feat))

class MacroStructureBranch(nn.Module):
    def __init__(self, in_ch: int, embed_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            ConvBNAct(in_ch, embed_dim, 1, 1, 0),
            ResidualBlock(embed_dim),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, c4: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fmap = self.proj(c4)
        emb = self.fc(self.pool(fmap).flatten(1))
        return fmap, emb

class MesoTextureBranch(nn.Module):
    def __init__(self, c2_ch: int, c3_ch: int, embed_dim: int, orientation_bins: int):
        super().__init__()
        self.c2_proj = ConvBNAct(c2_ch, embed_dim // 2, 1, 1, 0)
        self.c3_proj = ConvBNAct(c3_ch, embed_dim // 2, 1, 1, 0)
        self.fuse = nn.Sequential(
            ConvBNAct(embed_dim, embed_dim, 3, 1),
            ResidualBlock(embed_dim),
        )
        self.ori_head = nn.Conv2d(embed_dim, orientation_bins, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, c2: torch.Tensor, c3: torch.Tensor, gate: torch.Tensor | None = None):
        c2p = self.c2_proj(c2)
        c3p = self.c3_proj(c3)
        c3p = F.interpolate(c3p, size=c2p.shape[-2:], mode="bilinear", align_corners=False)
        fmap = self.fuse(torch.cat([c2p, c3p], dim=1))
        if gate is not None:
            g = F.interpolate(gate, size=fmap.shape[-2:], mode="bilinear", align_corners=False)
            fmap = fmap * (0.5 + g)
        ori_logits = self.ori_head(fmap)
        emb = self.fc(self.pool(fmap).flatten(1))
        return fmap, emb, ori_logits

class MicroSkinBranch(nn.Module):

    def __init__(self, c1_ch: int, c2_ch: int, embed_dim: int):
        super().__init__()
        self.c1_proj = ConvBNAct(c1_ch, embed_dim // 2, 1, 1, 0)
        self.c2_proj = ConvBNAct(c2_ch, embed_dim // 2, 1, 1, 0)
        self.local = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, 3, padding=1, groups=embed_dim, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, 1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.SiLU(inplace=True),
            ResidualBlock(embed_dim),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, c1: torch.Tensor, c2: torch.Tensor, gate: torch.Tensor | None = None):
        c1p = self.c1_proj(c1)
        c2p = self.c2_proj(c2)
        c1p = F.interpolate(c1p, size=c2p.shape[-2:], mode="bilinear", align_corners=False)
        fmap = self.local(torch.cat([c1p, c2p], dim=1))
        if gate is not None:
            g = F.interpolate(gate, size=fmap.shape[-2:], mode="bilinear", align_corners=False)
            fmap = fmap * (0.5 + g)
        emb = self.fc(self.pool(fmap).flatten(1))
        return fmap, emb

class CrossScaleConsistencyHead(nn.Module):

    def __init__(self, embed_dim: int):
        super().__init__()
        self.macro_to_map = ConvBNAct(embed_dim, embed_dim, 1, 1, 0)
        self.meso_proj = ConvBNAct(embed_dim, embed_dim, 1, 1, 0)
        self.predictor = nn.Sequential(
            ConvBNAct(embed_dim * 2, embed_dim, 3, 1),
            ResidualBlock(embed_dim),
            nn.Conv2d(embed_dim, embed_dim, 1),
        )

    def forward(self, macro_map: torch.Tensor, meso_map: torch.Tensor, target_size: tuple[int, int]):
        macro = self.macro_to_map(macro_map)
        macro = F.interpolate(macro, size=target_size, mode="bilinear", align_corners=False)
        meso = self.meso_proj(meso_map)
        meso = F.interpolate(meso, size=target_size, mode="bilinear", align_corners=False)
        return self.predictor(torch.cat([macro, meso], dim=1))

class MicroTextureDecoder(nn.Module):
    def __init__(self, embed_dim: int, out_channels: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            ConvBNAct(embed_dim, embed_dim, 3, 1),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBNAct(embed_dim, embed_dim // 2, 3, 1),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBNAct(embed_dim // 2, embed_dim // 4, 3, 1),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBNAct(embed_dim // 4, embed_dim // 8, 3, 1),
            nn.Conv2d(embed_dim // 8, out_channels, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, micro_map: torch.Tensor, out_size: tuple[int, int]) -> torch.Tensor:
        y = self.net(micro_map)
        if y.shape[-2:] != out_size:
            y = F.interpolate(y, size=out_size, mode="bilinear", align_corners=False)
        return y

class NormalityProjector(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(inplace=True),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, macro_emb: torch.Tensor, meso_emb: torch.Tensor, micro_emb: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([macro_emb, meso_emb, micro_emb], dim=1))
