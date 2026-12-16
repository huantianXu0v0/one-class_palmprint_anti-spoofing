from __future__ import annotations

import torch
import torch.nn.functional as F

from .losses import cross_scale_score

@torch.no_grad()
def anomaly_score(outputs: dict, x: torch.Tensor, mask: torch.Tensor, center: torch.Tensor, weights: dict) -> dict[str, torch.Tensor]:
    recon = outputs["recon"]
    if mask.shape[-2:] != x.shape[-2:]:
        mask = F.interpolate(mask, size=x.shape[-2:], mode="nearest")
    denom = mask.flatten(1).mean(dim=1).clamp_min(1e-6)
    rec = (torch.abs(x - recon) * mask).flatten(1).mean(dim=1) / denom                 # S_rec (Sec. 3.5): ||M*(X-X_hat)||_1 / ||M||_1
    cs = cross_scale_score(outputs["pred_micro"], outputs["micro_map"])                # S_cs: ||A_hat_micro - A_micro||^2
    z = F.normalize(outputs["z"], dim=1)
    c = F.normalize(center.view(1, -1), dim=1)
    oc = (z - c).pow(2).sum(dim=1)                                                      # S_oc: ||z - mu_z||^2

    scm = outputs.get("scm_pred", torch.zeros_like(x[:, :1]))                          # M_hat
    scm_score = scm.mean(dim=(1, 2, 3))                                                 # S_scm: Mean(M_hat)

    total = weights.get("alpha_rec", 0.35) * rec + weights.get("beta_cs", 1.0) * cs + weights.get("gamma_oc", 0.35) * oc + weights.get("delta_scm", 2.0) * scm_score   # S(X)=alpha*S_rec+beta*S_cs+gamma*S_oc+delta*S_scm
    return {"score": total, "score_rec": rec, "score_cs": cs, "score_oc": oc, "score_scm": scm_score}
