"""Multi-task composite loss functions (Equations 3-8 to 3-11)."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    """Per-image averaged soft Dice loss (Eq. 3-8)."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, seg_logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(seg_logits)
        dims = (1, 2, 3)
        inter = (probs * masks).sum(dim=dims)
        denom = probs.sum(dim=dims) + masks.sum(dim=dims)
        dice = (2.0 * inter + self.eps) / (denom + self.eps)
        return (1.0 - dice).mean()


class InverseFreqFocalLoss(nn.Module):
    """Binary multi-class (2-logit) Focal Loss with inverse-frequency alpha_c (Eq. 3-10)."""

    def __init__(self, alpha: Tuple[float, float] = (0.5, 0.5), gamma: float = 2.0) -> None:
        super().__init__()
        self.register_buffer("alpha", torch.tensor(alpha, dtype=torch.float32))
        self.gamma = gamma

    def forward(self, cls_logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(cls_logits, dim=1)
        probs = log_probs.exp()
        labels = labels.long()
        pt = probs.gather(1, labels.unsqueeze(1)).squeeze(1)
        log_pt = log_probs.gather(1, labels.unsqueeze(1)).squeeze(1)
        at = self.alpha.to(cls_logits.device)[labels]
        loss = -at * ((1.0 - pt) ** self.gamma) * log_pt
        return loss.mean()


class MultiTaskCompositeLoss(nn.Module):
    """Composite loss L = lambda_seg * (eta*L_Dice + (1-eta)*L_BCE) + lambda_cls * L_Focal."""

    def __init__(
        self,
        task_mode: str = "joint",
        eta: float = 0.5,
        lambda_seg: float = 0.5,
        lambda_cls: float = 0.5,
        class_alpha: Tuple[float, float] = (0.5, 0.5),
        gamma: float = 2.0,
    ) -> None:
        super().__init__()
        self.task_mode = task_mode
        self.eta = eta
        self.lambda_seg = 1.0 if task_mode == "seg" else (0.0 if task_mode == "cls" else lambda_seg)
        self.lambda_cls = 1.0 if task_mode == "cls" else (0.0 if task_mode == "seg" else lambda_cls)
        self.dice = SoftDiceLoss()
        self.bce = nn.BCEWithLogitsLoss()
        self.focal = InverseFreqFocalLoss(alpha=class_alpha, gamma=gamma)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        masks: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        total = torch.tensor(0.0, device=next(iter(outputs.values())).device)
        res: Dict[str, torch.Tensor] = {}

        if self.task_mode in ("seg", "joint") and masks is not None:
            l_dice = self.dice(outputs["seg_logits"], masks)
            l_bce = self.bce(outputs["seg_logits"], masks)
            l_seg = self.eta * l_dice + (1.0 - self.eta) * l_bce
            total = total + self.lambda_seg * l_seg
            res["loss_dice"] = l_dice.detach()
            res["loss_bce"] = l_bce.detach()
            res["loss_seg"] = l_seg.detach()

        if self.task_mode in ("cls", "joint") and labels is not None:
            l_focal = self.focal(outputs["cls_logits"], labels)
            total = total + self.lambda_cls * l_focal
            res["loss_focal"] = l_focal.detach()

        res["loss"] = total
        return res
