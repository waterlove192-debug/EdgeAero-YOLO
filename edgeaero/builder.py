# -*- coding: utf-8 -*-
"""Model builders for EdgeAero-YOLO and controlled stage-P5 attention / head ablations."""

import copy
from typing import Dict, List, Optional, Union

import torch

from .scb import (
    AttnFFNBlock,
    CBAMAttention,
    CoordAttention,
    ECAAttention,
    SEAttention,
    SharedContextBlock,
)
from .cor import install_cor_head, install_coral_head


def build_attention_variant(
    pretrained_weights: str,
    variant: str = "SCB",
    nc: int = 10,
    names: Optional[Union[List[str], Dict[int, str]]] = None,
    seed: int = 42,
):
    """Build a YOLO11n model swapping only stage-P5 C2PSA (model.10.m.0) with the target variant.

    Supported variants: 'C2PSA' (baseline), 'SE', 'ECA', 'CBAM', 'CoordAtt', 'SCB'.
    All outside-block COCO weights are preserved bit-for-bit.
    """
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel

    torch.manual_seed(seed)
    base = YOLO(str(pretrained_weights))
    cfg = copy.deepcopy(base.model.yaml)
    cfg["nc"] = nc
    model = DetectionModel(cfg, nc=nc, verbose=False).cpu().float()

    src = base.model.cpu().float().state_dict()
    tgt = model.state_dict()
    compat = {k: v for k, v in src.items() if k in tgt and v.shape == tgt[k].shape}
    model.load_state_dict(compat, strict=False)
    if names is not None:
        model.names = dict(enumerate(names)) if isinstance(names, list) else dict(names)

    c = model.model[10].c
    orig_psa = model.model[10].m[0]

    torch.manual_seed(seed)
    v = variant.upper()
    if v == "C2PSA":
        pass
    elif v == "SE":
        model.model[10].m[0] = AttnFFNBlock(SEAttention(c, 16), copy.deepcopy(orig_psa.ffn))
    elif v == "ECA":
        model.model[10].m[0] = AttnFFNBlock(ECAAttention(c), copy.deepcopy(orig_psa.ffn))
    elif v == "CBAM":
        model.model[10].m[0] = AttnFFNBlock(CBAMAttention(c, 16, 7), copy.deepcopy(orig_psa.ffn))
    elif v == "COORDATT":
        model.model[10].m[0] = AttnFFNBlock(CoordAttention(c, 16), copy.deepcopy(orig_psa.ffn))
    elif v in ("SCB", "A4"):
        model.model[10].m[0] = SharedContextBlock(c, ratio=0.5)
    else:
        raise ValueError(f"Unknown attention variant: {variant!r}")
    return model


def build_edgeaero_yolo(
    pretrained_weights: str,
    nc: int = 10,
    names: Optional[Union[List[str], Dict[int, str]]] = None,
    head_mode: str = "COR",
    thresholds: int = 15,
    monotonic_gain: float = 0.1,
    seed: int = 42,
):
    """Build complete EdgeAero-YOLO (Stage-1 SCB + Stage-2 COR head).

    Also supports head_mode in {'DFL', 'DIRECT', 'COR', 'CORAL_INT', 'CORAL_FRAC'}
    for controlled mechanism ablations on the identical SCB trunk.
    """
    model = build_attention_variant(
        pretrained_weights=pretrained_weights,
        variant="SCB",
        nc=nc,
        names=names,
        seed=seed,
    )
    hm = head_mode.upper()
    if hm == "DFL":
        return model
    if hm in ("COR", "DIRECT"):
        return install_cor_head(model, mode=hm, thresholds=thresholds, monotonic_gain=monotonic_gain, seed=seed)
    if hm in ("CORAL_INT", "CORAL_FRAC"):
        return install_coral_head(model, mode=hm, thresholds=thresholds, seed=seed)
    raise ValueError(f"Unknown head_mode: {head_mode!r}")
