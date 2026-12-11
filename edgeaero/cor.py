# -*- coding: utf-8 -*-
"""Stage 2: Continuous Ordinal Regression (COR) Head and Shared-Weight CORAL Baselines.

Replaces Softmax-based Distribution Focal Loss (DFL) with K=15 ordered thresholds
trained via continuous fractional survival targets and a differentiable soft
monotonicity regularizer. Eliminates NPU Softmax fallback and anchor-count cliffs
while maintaining fine INT8 output quantization resolution.
"""

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.loss import v8DetectionLoss
    from ultralytics.utils.metrics import bbox_iou
    from ultralytics.utils.tal import bbox2dist, dist2bbox
    _HAS_ULTRALYTICS = True
except ImportError:
    DetectionModel = nn.Module
    v8DetectionLoss = object
    bbox_iou = None
    bbox2dist = None
    dist2bbox = None
    _HAS_ULTRALYTICS = False


def ordinal_targets(distances: torch.Tensor, thresholds: int = 15) -> torch.Tensor:
    """Continuous fractional survival targets:
        t_k(d) = clip(clip(d, 0, K) - k, 0, 1)
    Satisfies sum_{k=0}^{K-1} t_k(d) == clip(d, 0, K) and t_{k+1}(d) <= t_k(d).
    """
    k = torch.arange(thresholds, device=distances.device, dtype=distances.dtype)
    return (distances.clamp(0, thresholds).unsqueeze(-1) - k).clamp(0, 1)


def coral_integer_targets(distances: torch.Tensor, thresholds: int = 15) -> torch.Tensor:
    """Classical CORAL binary rank targets: y_k = 1[round(clip(d, 0, K)) > k]."""
    r = distances.clamp(0, thresholds).round().unsqueeze(-1)
    k = torch.arange(thresholds, device=distances.device, dtype=distances.dtype)
    return (r > k).to(distances.dtype)


class OrdinalExpectation(nn.Module):
    """Decodes 4K regression logits into 4 side distances via elementwise Sigmoid summation."""

    def __init__(self, thresholds: int = 15):
        super().__init__()
        self.thresholds = thresholds

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, a = x.shape
        return x.reshape(b, 4, self.thresholds, a).sigmoid().sum(2)


class CORBoxLoss(nn.Module):
    """CIoU + weighted BCE on fractional survival targets + soft monotonicity penalty."""

    def __init__(self, thresholds: int = 15, monotonic_gain: float = 0.1):
        super().__init__()
        self.thresholds = thresholds
        self.monotonic_gain = monotonic_gain
        self.latest: Dict[str, float] = {}

    def forward(
        self,
        pred_dist: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_scores_sum: torch.Tensor,
        fg_mask: torch.Tensor,
        imgsz: torch.Tensor,
        stride: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not _HAS_ULTRALYTICS:
            raise ImportError("ultralytics is required for CORBoxLoss.")
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)
        iou_loss = ((1.0 - iou) * weight).sum() / target_scores_sum

        distances = bbox2dist(anchor_points, target_bboxes)[fg_mask].float()
        logits = pred_dist[fg_mask].reshape(-1, 4, self.thresholds).float()
        target = ordinal_targets(distances, self.thresholds)

        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean((-1, -2)).unsqueeze(-1)
        p = logits.sigmoid()
        ordering = F.relu(p[..., 1:] - p[..., :-1]).mean((-1, -2)).unsqueeze(-1)

        ordinal_loss = (bce * weight).sum() / target_scores_sum
        monotonic_loss = (ordering * weight).sum() / target_scores_sum

        with torch.no_grad():
            self.latest = {
                "ordinal_bce": float(ordinal_loss),
                "monotonic_penalty": float(monotonic_loss),
                "foreground": int(fg_mask.sum()),
                "ordering_violation_fraction": float((p[..., 1:] > p[..., :-1]).float().mean()),
                "target_saturation_fraction": float((distances >= self.thresholds).float().mean()),
            }
        return iou_loss, ordinal_loss + self.monotonic_gain * monotonic_loss


class CORDetectionLoss(v8DetectionLoss):
    """Ultralytics detection loss using CORBoxLoss and Sigmoid-sum box decoding."""

    def __init__(self, model):
        super().__init__(model)
        head = model.model[-1]
        self.bbox_loss = CORBoxLoss(head.reg_max, head.monotonic_gain).to(self.device)
        self.use_dfl = False

    def bbox_decode(self, anchor_points: torch.Tensor, pred_dist: torch.Tensor) -> torch.Tensor:
        b, a, _ = pred_dist.shape
        distances = pred_dist.reshape(b, a, 4, self.reg_max).sigmoid().sum(-1)
        return dist2bbox(distances, anchor_points, xywh=False)


class CORRegressionDetectionModel(DetectionModel):
    """DetectionModel subclass selecting CORDetectionLoss (COR) or v8DetectionLoss (Direct)."""

    def init_criterion(self):
        if self.model[-1].regression_mode == "COR":
            return CORDetectionLoss(self)
        return v8DetectionLoss(self)


def install_cor_head(model, mode: str = "COR", thresholds: int = 15, monotonic_gain: float = 0.1, seed: int = 42):
    """Replace only the terminal regression 1x1 convolutions of a YOLO Detect head.

    Preserves all backbone, neck, and classification weights bit-for-bit.
    Supports mode='COR' (decoupled K=15 thresholds) and mode='DIRECT' (scalar reg_max=1 ablation).
    """
    if mode not in ("COR", "DIRECT"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'COR' or 'DIRECT'.")
    model.__class__ = CORRegressionDetectionModel
    head = model.model[-1]
    if getattr(head, "end2end", False):
        raise ValueError("install_cor_head expects a standard one-to-many Detect head.")

    head.regression_mode = mode
    head.monotonic_gain = monotonic_gain
    head.reg_max = 1 if mode == "DIRECT" else thresholds
    head.no = head.nc + 4 * head.reg_max

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for branch in head.cv2:
            old = branch[-1]
            new = nn.Conv2d(old.in_channels, 4 * head.reg_max, kernel_size=1)
            with torch.no_grad():
                if mode == "DIRECT":
                    new.bias.fill_(2.0)
                else:
                    # Ordered threshold initialization yielding initial expected distance ~2 cells
                    init_b = (2.0 - (torch.arange(thresholds, dtype=torch.float32) + 0.5)).repeat(4)
                    new.bias.copy_(init_b)
            branch[-1] = new

    head.dfl = nn.Identity() if mode == "DIRECT" else OrdinalExpectation(thresholds)
    head.shape = None
    model.criterion = None
    if hasattr(model, "yaml") and isinstance(model.yaml, dict):
        model.yaml["reg_max"] = head.reg_max
        model.yaml["localization_protocol"] = mode
    return model


# ---------------------------------------------------------------------------
# Shared-Weight Ordinal Baselines (CORAL / CORAL-Frac) for Mechanism Ablation
# ---------------------------------------------------------------------------

class CORALOrdinalConv(nn.Module):
    """Shared-projection ordinal output layer (Cao et al., PRL 2020):
    4 shared 1x1 projections g_s(x) + 4xK independent learnable threshold biases b_{s,k}.
    """

    def __init__(self, in_channels: int, sides: int = 4, thresholds: int = 15):
        super().__init__()
        self.in_channels = in_channels
        self.sides = sides
        self.thresholds = thresholds
        self.shared_proj = nn.Conv2d(in_channels, sides, kernel_size=1, bias=False)
        self.threshold_bias = nn.Parameter(torch.empty(sides, thresholds))
        with torch.no_grad():
            init_b = (2.0 - (torch.arange(thresholds, dtype=torch.float32) + 0.5)).unsqueeze(0).repeat(sides, 1)
            self.threshold_bias.copy_(init_b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.shared_proj(x)
        z = g.unsqueeze(2) + self.threshold_bias.view(1, self.sides, self.thresholds, 1, 1)
        return z.reshape(g.shape[0], self.sides * self.thresholds, g.shape[2], g.shape[3])

    def to_replicated_conv2d(self) -> nn.Conv2d:
        """Fold shared weights + biases into an algebraically identical 4K-channel 1x1 Conv2d."""
        conv = nn.Conv2d(self.in_channels, self.sides * self.thresholds, kernel_size=1, bias=True)
        with torch.no_grad():
            w_rep = (
                self.shared_proj.weight.unsqueeze(1)
                .repeat(1, self.thresholds, 1, 1, 1)
                .reshape(self.sides * self.thresholds, self.in_channels, 1, 1)
            )
            b_rep = self.threshold_bias.reshape(self.sides * self.thresholds)
            conv.weight.copy_(w_rep)
            conv.bias.copy_(b_rep)
        return conv


class CORALBoxLoss(nn.Module):
    """Shared-weight CORAL / CORAL-Frac box regression loss."""

    def __init__(self, thresholds: int = 15, target_type: str = "integer"):
        super().__init__()
        if target_type not in ("integer", "fractional"):
            raise ValueError(f"Unsupported target_type={target_type!r}")
        self.thresholds = thresholds
        self.target_type = target_type
        self.latest: Dict[str, float] = {}

    def forward(
        self,
        pred_dist: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_scores_sum: torch.Tensor,
        fg_mask: torch.Tensor,
        imgsz: torch.Tensor,
        stride: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not _HAS_ULTRALYTICS:
            raise ImportError("ultralytics is required for CORALBoxLoss.")
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)
        iou_loss = ((1.0 - iou) * weight).sum() / target_scores_sum

        distances = bbox2dist(anchor_points, target_bboxes)[fg_mask].float()
        logits = pred_dist[fg_mask].reshape(-1, 4, self.thresholds).float()
        if self.target_type == "integer":
            target = coral_integer_targets(distances, self.thresholds)
        else:
            target = ordinal_targets(distances, self.thresholds)

        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean((-1, -2)).unsqueeze(-1)
        ordinal_loss = (bce * weight).sum() / target_scores_sum
        with torch.no_grad():
            p = logits.sigmoid()
            self.latest = {
                "ordinal_bce": float(ordinal_loss),
                "ordering_violation_fraction": float((p[..., 1:] > p[..., :-1] + 1e-6).float().mean()),
            }
        return iou_loss, ordinal_loss


class CORALDetectionLoss(v8DetectionLoss):
    def __init__(self, model):
        super().__init__(model)
        head = model.model[-1]
        t_type = "integer" if head.regression_mode == "CORAL_INT" else "fractional"
        self.bbox_loss = CORALBoxLoss(head.reg_max, target_type=t_type).to(self.device)
        self.use_dfl = False

    def bbox_decode(self, anchor_points: torch.Tensor, pred_dist: torch.Tensor) -> torch.Tensor:
        b, a, _ = pred_dist.shape
        distances = pred_dist.reshape(b, a, 4, self.reg_max).sigmoid().sum(-1)
        return dist2bbox(distances, anchor_points, xywh=False)


class CORALRegressionDetectionModel(DetectionModel):
    def init_criterion(self):
        return CORALDetectionLoss(self)


def install_coral_head(model, mode: str = "CORAL_INT", thresholds: int = 15, seed: int = 42):
    """Install CORAL (integer targets) or CORAL-Frac (continuous fractional targets) head."""
    if mode not in ("CORAL_INT", "CORAL_FRAC"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'CORAL_INT' or 'CORAL_FRAC'.")
    model.__class__ = CORALRegressionDetectionModel
    head = model.model[-1]
    head.regression_mode = mode
    head.reg_max = thresholds
    head.no = head.nc + 4 * head.reg_max
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for branch in head.cv2:
            old = branch[-1]
            branch[-1] = CORALOrdinalConv(old.in_channels, sides=4, thresholds=thresholds)
    head.dfl = OrdinalExpectation(thresholds)
    head.shape = None
    model.criterion = None
    if hasattr(model, "yaml") and isinstance(model.yaml, dict):
        model.yaml["reg_max"] = head.reg_max
        model.yaml["localization_protocol"] = mode
    return model
