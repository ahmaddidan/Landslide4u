"""
Loss Functions for Severely Imbalanced Semantic Segmentation (Landslide4Sense ~1.78% positive pixels).
Includes:
- BatchDiceLoss: Batch-aggregated Dice loss avoiding zero-division instability on empty patches.
- BCEDiceLoss: Weighted combination of BCEWithLogitsLoss + BatchDiceLoss (supports dice_weight=0.0 for A2).
- FocalDiceLoss: Optional Binary Focal Loss + BatchDiceLoss for hard small landslide scars.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class BatchDiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits).contiguous().view(-1)
        targets_flat = targets.contiguous().view(-1).float()

        intersection = (probs * targets_flat).sum()
        union = probs.sum() + targets_flat.sum()
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice


class BCEDiceLoss(nn.Module):
    def __init__(
        self,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        smooth: float = 1.0,
        pos_weight: Optional[float] = None,
    ):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        pw = torch.tensor([pos_weight], dtype=torch.float32) if pos_weight is not None else None
        self.bce_loss = nn.BCEWithLogitsLoss(pos_weight=pw)
        self.dice_loss = BatchDiceLoss(smooth=smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.dim() == 3:
            targets = targets.unsqueeze(1)
        targets = targets.float()

        total_loss = torch.tensor(0.0, device=logits.device, dtype=logits.dtype)
        if self.bce_weight > 0.0:
            if self.bce_loss.pos_weight is not None and self.bce_loss.pos_weight.device != logits.device:
                self.bce_loss.pos_weight = self.bce_loss.pos_weight.to(logits.device)
            total_loss = total_loss + self.bce_weight * self.bce_loss(logits, targets)

        if self.dice_weight > 0.0:
            total_loss = total_loss + self.dice_weight * self.dice_loss(logits, targets)

        return total_loss


class FocalDiceLoss(nn.Module):
    def __init__(
        self,
        focal_weight: float = 1.0,
        dice_weight: float = 1.0,
        alpha: float = 0.75,
        gamma: float = 2.0,
        smooth: float = 1.0,
    ):
        super().__init__()
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight
        self.alpha = alpha
        self.gamma = gamma
        self.dice_loss = BatchDiceLoss(smooth=smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.dim() == 3:
            targets = targets.unsqueeze(1)
        targets = targets.float()

        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
        focal = (alpha_t * ((1.0 - pt) ** self.gamma) * bce).mean()

        return self.focal_weight * focal + self.dice_weight * self.dice_loss(logits, targets)


def build_loss(loss_cfg: dict) -> nn.Module:
    loss_type = loss_cfg.get("type", "bce_dice").lower()
    if loss_type == "focal_dice":
        return FocalDiceLoss(
            focal_weight=float(loss_cfg.get("focal_weight", 1.0)),
            dice_weight=float(loss_cfg.get("dice_weight", 1.0)),
            alpha=float(loss_cfg.get("alpha", 0.75)),
            gamma=float(loss_cfg.get("gamma", 2.0)),
            smooth=float(loss_cfg.get("smooth", 1.0)),
        )
    return BCEDiceLoss(
        bce_weight=float(loss_cfg.get("bce_weight", 1.0)),
        dice_weight=float(loss_cfg.get("dice_weight", 1.0)),
        smooth=float(loss_cfg.get("smooth", 1.0)),
        pos_weight=loss_cfg.get("pos_weight", None),
    )
