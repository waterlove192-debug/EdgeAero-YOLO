# -*- coding: utf-8 -*-
"""EdgeAero-YOLO: Hardware-Compiler-Quantization Co-Design for Consumer Edge NPUs."""

from .scb import (
    SharedContextBlock,
    SEAttention,
    ECAAttention,
    CBAMAttention,
    CoordAttention,
    AttnFFNBlock,
)
from .cor import (
    ordinal_targets,
    coral_integer_targets,
    OrdinalExpectation,
    CORBoxLoss,
    CORDetectionLoss,
    CORRegressionDetectionModel,
    CORALOrdinalConv,
    CORALBoxLoss,
    CORALDetectionLoss,
    CORALRegressionDetectionModel,
    install_cor_head,
    install_coral_head,
)
from .pgr import (
    make_fixed_sum_weight,
    PGRDetectWrapper,
    RKNNTwoOutputWrapper,
    refactor_cor_onnx_to_pgr,
)
from .trc import (
    DEFAULT_TRC_PATTERNS,
    find_trc_tensors,
    estimate_trc_bounds_onnx,
    patch_rknn_quant_cfg,
)
from .builder import build_edgeaero_yolo, build_attention_variant
from .pipeline import FastLetterboxPool, SeamlessH264Stream

__all__ = [
    "SharedContextBlock",
    "SEAttention",
    "ECAAttention",
    "CBAMAttention",
    "CoordAttention",
    "AttnFFNBlock",
    "ordinal_targets",
    "coral_integer_targets",
    "OrdinalExpectation",
    "CORBoxLoss",
    "CORDetectionLoss",
    "CORRegressionDetectionModel",
    "CORALOrdinalConv",
    "CORALBoxLoss",
    "CORALDetectionLoss",
    "CORALRegressionDetectionModel",
    "install_cor_head",
    "install_coral_head",
    "make_fixed_sum_weight",
    "PGRDetectWrapper",
    "RKNNTwoOutputWrapper",
    "refactor_cor_onnx_to_pgr",
    "DEFAULT_TRC_PATTERNS",
    "find_trc_tensors",
    "estimate_trc_bounds_onnx",
    "patch_rknn_quant_cfg",
    "build_edgeaero_yolo",
    "build_attention_variant",
    "FastLetterboxPool",
    "SeamlessH264Stream",
]
