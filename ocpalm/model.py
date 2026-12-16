from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones import MultiScaleEncoder
from .modules import (
    CrossScaleConsistencyHead,
    MacroStructureBranch,
    MesoTextureBranch,
    MicroSkinBranch,
    MicroTextureDecoder,
    NormalityProjector,
    SpatialReliabilityGate,
)


class OCPalmNet(nn.Module):

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 48,
        embed_dim: int = 192,
        orientation_bins: int = 12,
        reliability_gate: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = MultiScaleEncoder(in_channels, base_channels, dropout=dropout)
        ch = self.encoder.out_channels
        self.use_gate = reliability_gate
        self.gate = SpatialReliabilityGate(ch["c1"]) if reliability_gate else None

        self.macro = MacroStructureBranch(ch["c4"], embed_dim)
        self.meso = MesoTextureBranch(ch["c2"], ch["c3"], embed_dim, orientation_bins)
        self.micro = MicroSkinBranch(ch["c1"], ch["c2"], embed_dim)
        self.cs_head = CrossScaleConsistencyHead(embed_dim)
        self.decoder = MicroTextureDecoder(embed_dim, out_channels=in_channels)
        self.projector = NormalityProjector(embed_dim)

        self.scm_head = nn.Sequential(
            nn.Conv2d(embed_dim, base_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(base_channels, 1, kernel_size=3, padding=1)
        )

    @staticmethod
    def apply_mask(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if mask is None:
            return x
        if mask.shape[-2:] != x.shape[-2:]:
            mask = F.interpolate(mask, size=x.shape[-2:], mode="nearest")
        fill = x.mean(dim=(-2, -1), keepdim=True).detach()
        return x * (1.0 - mask) + fill * mask

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        x_in = self.apply_mask(x, mask)
        feats = self.encoder(x_in)
        gate = self.gate(feats["c1"]) if self.gate is not None else None

        macro_map, macro_emb = self.macro(feats["c4"])
        meso_map, meso_emb, ori_logits = self.meso(feats["c2"], feats["c3"], gate)
        micro_map, micro_emb = self.micro(feats["c1"], feats["c2"], gate)
        pred_micro = self.cs_head(macro_map, meso_map, micro_map.shape[-2:])
        recon = self.decoder(micro_map, out_size=x.shape[-2:])
        z = self.projector(macro_emb, meso_emb, micro_emb)

        scm_logits = self.scm_head(micro_map)
        scm_logits_up = F.interpolate(scm_logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        scm_pred = torch.sigmoid(scm_logits_up)

        return {
            "recon": recon,
            "macro_map": macro_map,
            "meso_map": meso_map,
            "micro_map": micro_map,
            "pred_micro": pred_micro,
            "macro_emb": macro_emb,
            "meso_emb": meso_emb,
            "micro_emb": micro_emb,
            "z": z,
            "ori_logits": ori_logits,
            "gate": gate if gate is not None else torch.ones_like(feats["c1"][:, :1]),
            "scm_logits": scm_logits_up,
            "scm_pred": scm_pred,
        }

def build_model_from_config(cfg: dict) -> OCPalmNet:
    m = cfg.get("model", cfg)
    return OCPalmNet(
        in_channels=int(m.get("in_channels", 3)),
        base_channels=int(m.get("base_channels", 48)),
        embed_dim=int(m.get("embed_dim", 192)),
        orientation_bins=int(m.get("orientation_bins", 12)),
        reliability_gate=bool(m.get("reliability_gate", True)),
        dropout=float(m.get("dropout", 0.1)),
    )
