"""Le tre loss del confronto; i pixel IGNORE (fuori area valida) non contano."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CORAL, IGNORE


class SoftDiceLoss(nn.Module):
    """1 - soft Dice del corallo sui pixel validi."""

    def __init__(self, ignore_index=IGNORE, eps=1e-6):
        super().__init__()
        self.ignore_index, self.eps = ignore_index, eps

    def forward(self, logits, target):
        valid = target != self.ignore_index
        p = logits.softmax(1)[:, CORAL][valid]
        y = (target[valid] == CORAL).float()
        dice = (2 * (p * y).sum() + self.eps) / (p.sum() + y.sum() + self.eps)
        return 1 - dice


class SegLoss(nn.Module):
    """'ce': cross-entropy · 'wce': CE con peso del corallo ·
    'ce_dice': CE + lambda (1 - soft Dice)."""

    def __init__(self, kind="ce", coral_weight=None, dice_lambda=1.0, ignore_index=IGNORE):
        super().__init__()
        if kind not in {"ce", "wce", "ce_dice"}:
            raise ValueError(f"loss sconosciuta: {kind}")
        if kind == "wce" and coral_weight is None:
            raise ValueError("'wce' richiede coral_weight")
        self.kind, self.lam, self.ignore_index = kind, dice_lambda, ignore_index
        w = torch.tensor([1.0, float(coral_weight)]) if kind == "wce" else torch.empty(0)
        self.register_buffer("w", w)
        self.dice = SoftDiceLoss(ignore_index) if kind == "ce_dice" else None

    def forward(self, logits, target):
        w = self.w if self.w.numel() else None
        loss = F.cross_entropy(logits, target, weight=w, ignore_index=self.ignore_index)
        if self.dice is not None:
            loss = loss + self.lam * self.dice(logits, target)
        return loss


def loss_from_cfg(cfg):
    return SegLoss(cfg["loss"], cfg["coral_weight"], cfg["dice_lambda"], cfg["ignore_index"])
