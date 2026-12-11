# -*- coding: utf-8 -*-
"""Stage 3: Zero-Retrain Per-Scale Graph Refactoring (COR-PGR).

Commutes elementwise Sigmoid and a frozen binary 1x1 summation convolution W_fix
BEFORE cross-scale spatial concatenation in 4-D NCHW layout, shrinking pre-concatenation
regression tensors by 15x and eliminating host-CPU Transpose fallbacks on edge NPUs.

Provides both:
  1. PGRDetectWrapper: direct PyTorch-to-ONNX COR-PGR export wrapper (zero retraining).
  2. refactor_cor_onnx_to_pgr: post-export ONNX graph transformation + numerical audit.
"""

import copy
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from .cor import CORALOrdinalConv


def make_fixed_sum_weight(sides: int = 4, thresholds: int = 15) -> np.ndarray:
    """Construct frozen binary reduction kernel W_fix in {0, 1}^{sides x (sides*thresholds) x 1 x 1}."""
    w = np.zeros((sides, sides * thresholds, 1, 1), dtype=np.float32)
    for s in range(sides):
        w[s, s * thresholds : (s + 1) * thresholds, 0, 0] = 1.0
    return w


class RKNNTwoOutputWrapper(nn.Module):
    """Standard 2-output export wrapper returning (distances [B, 4, A], scores [B, nc, A])."""

    def __init__(self, det_model: nn.Module):
        super().__init__()
        self.det_model = det_model

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        y = []
        for m in self.det_model.model[:-1]:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.det_model.save else None)
        head = self.det_model.model[-1]
        feats = [x if j == -1 else y[j] for j in head.f]
        bs = feats[0].shape[0]
        reg_max = head.reg_max
        nc = head.nc
        boxes_list, cls_list = [], []
        for i in range(head.nl):
            boxes_list.append(head.cv2[i](feats[i]).view(bs, 4 * reg_max, -1))
            cls_list.append(head.cv3[i](feats[i]).view(bs, nc, -1))
        box_cat = torch.cat(boxes_list, dim=2)
        cls_cat = torch.cat(cls_list, dim=2)
        distances = head.dfl(box_cat)
        scores = cls_cat.sigmoid()
        return distances, scores


class PGRDetectWrapper(nn.Module):
    """Zero-retrain COR-PGR wrapper applying Sigmoid + frozen 1x1 W_fix per FPN scale.

    Algebraically identical to naive post-concatenation COR decoding, while eliminating
    Softmax, Transpose, and ReduceSum operators from the exported ONNX graph.
    Also transparently folds CORALOrdinalConv into a 60-ch 1x1 Conv2d if present.
    """

    def __init__(self, base_model: nn.Module, thresholds: int = 15, fuse: bool = True):
        super().__init__()
        self.m = copy.deepcopy(base_model).cpu().float().eval()
        head = self.m.model[-1]
        for branch in head.cv2:
            if isinstance(branch[-1], CORALOrdinalConv):
                branch[-1] = branch[-1].to_replicated_conv2d()
        if fuse and hasattr(self.m, "fuse"):
            self.m.fuse()

        self.thresholds = thresholds
        w_fix = torch.from_numpy(make_fixed_sum_weight(4, thresholds))
        self.sum_convs = nn.ModuleList()
        for _ in range(head.nl):
            conv = nn.Conv2d(4 * thresholds, 4, kernel_size=1, bias=False)
            with torch.no_grad():
                conv.weight.copy_(w_fix)
            for p in conv.parameters():
                p.requires_grad_(False)
            self.sum_convs.append(conv)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        y = []
        for layer in self.m.model[:-1]:
            if layer.f != -1:
                x = y[layer.f] if isinstance(layer.f, int) else [x if j == -1 else y[j] for j in layer.f]
            x = layer(x)
            y.append(x if layer.i in self.m.save else None)

        head = self.m.model[-1]
        feats = [x if j == -1 else y[j] for j in head.f]
        bs = feats[0].shape[0]
        nc = head.nc

        dist_scales: List[torch.Tensor] = []
        cls_scales: List[torch.Tensor] = []
        for i in range(head.nl):
            z = head.cv2[i](feats[i])                       # (B, 4K, H_i, W_i)
            d = self.sum_convs[i](torch.sigmoid(z))         # (B, 4,  H_i, W_i)
            dist_scales.append(d.reshape(bs, 4, -1))
            c = head.cv3[i](feats[i])                       # (B, nc, H_i, W_i)
            cls_scales.append(c.reshape(bs, nc, -1))

        distances = torch.cat(dist_scales, dim=2)           # (B, 4,  A)
        scores = torch.sigmoid(torch.cat(cls_scales, dim=2))  # (B, nc, A)
        return distances, scores


def refactor_cor_onnx_to_pgr(
    src_onnx: Union[str, Path],
    dst_onnx: Union[str, Path],
    imgsz: int = 640,
    num_classes: int = 10,
    thresholds: int = 15,
    reg_outputs: Optional[List[str]] = None,
    cls_outputs: Optional[List[str]] = None,
    verify: bool = True,
) -> Dict[str, object]:
    """Post-export ONNX graph transformation: convert a naive COR ONNX graph to COR-PGR.

    Extracts the backbone + neck + head trunks up to the per-scale regression/classification
    convolutions and appends per-scale Sigmoid -> frozen 1x1 Conv(W_fix) -> Reshape -> Concat.
    """
    import onnx
    from onnx import helper as H, numpy_helper as N

    src_onnx = Path(src_onnx)
    dst_onnx = Path(dst_onnx)
    dst_onnx.parent.mkdir(parents=True, exist_ok=True)

    reg_names = reg_outputs or [f"/model.23/cv2.{i}/cv2.{i}.2/Conv_output_0" for i in range(3)]
    cls_names = cls_outputs or [f"/model.23/cv3.{i}/cv3.{i}.2/Conv_output_0" for i in range(3)]
    strides = (8, 16, 32)
    grid_sizes = [imgsz // s for s in strides]
    total_anchors = sum(n * n for n in grid_sizes)

    tmp_trunks = dst_onnx.with_suffix(".trunks.tmp.onnx")
    onnx.utils.extract_model(str(src_onnx), str(tmp_trunks), ["images"], reg_names + cls_names)
    g = onnx.load(str(tmp_trunks))
    tmp_trunks.unlink(missing_ok=True)

    fixed_w = make_fixed_sum_weight(4, thresholds)
    g.graph.initializer.append(N.from_array(fixed_w, "pgr_fixed_sum"))

    def add_const(name: str, val: np.ndarray):
        g.graph.initializer.append(N.from_array(val, name))

    def add_node(op: str, ins: List[str], out: str, **kw):
        g.graph.node.append(H.make_node(op, ins, [out], name=f"/pgr/{op}_{out}", **kw))

    douts, couts = [], []
    for i, n in enumerate(grid_sizes):
        add_node("Sigmoid", [reg_names[i]], f"pgr_prob_{i}")
        add_node("Conv", [f"pgr_prob_{i}", "pgr_fixed_sum"], f"pgr_dist4d_{i}", kernel_shape=[1, 1])
        add_const(f"pgr_dshape_{i}", np.array([1, 4, n * n], dtype=np.int64))
        add_const(f"pgr_cshape_{i}", np.array([1, num_classes, n * n], dtype=np.int64))
        add_node("Reshape", [f"pgr_dist4d_{i}", f"pgr_dshape_{i}"], f"pgr_dist3d_{i}")
        add_node("Reshape", [cls_names[i], f"pgr_cshape_{i}"], f"pgr_cls3d_{i}")
        douts.append(f"pgr_dist3d_{i}")
        couts.append(f"pgr_cls3d_{i}")

    add_node("Concat", douts, "distances", axis=2)
    add_node("Concat", couts, "pgr_cls_logits", axis=2)
    add_node("Sigmoid", ["pgr_cls_logits"], "scores")

    del g.graph.output[:]
    g.graph.output.extend([
        H.make_tensor_value_info("distances", onnx.TensorProto.FLOAT, [1, 4, total_anchors]),
        H.make_tensor_value_info("scores", onnx.TensorProto.FLOAT, [1, num_classes, total_anchors]),
    ])

    forbidden = [n.op_type for n in g.graph.node if n.op_type in ("Softmax", "Transpose", "ReduceSum")]
    if forbidden:
        raise RuntimeError(f"Unexpected forbidden ops found in COR-PGR graph: {set(forbidden)}")

    onnx.checker.check_model(g)
    onnx.save(g, str(dst_onnx))

    report: Dict[str, object] = {
        "src_onnx": str(src_onnx),
        "dst_onnx": str(dst_onnx),
        "imgsz": imgsz,
        "total_anchors": total_anchors,
        "forbidden_ops": 0,
    }

    if verify:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        s_ref = ort.InferenceSession(str(src_onnx), sess_options=opts, providers=["CPUExecutionProvider"])
        s_pgr = ort.InferenceSession(str(dst_onnx), sess_options=opts, providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(42)
        x = rng.random((1, 3, imgsz, imgsz), dtype=np.float32)
        ref_d, ref_s = s_ref.run(None, {s_ref.get_inputs()[0].name: x})
        pgr_d, pgr_s = s_pgr.run(None, {s_pgr.get_inputs()[0].name: x})
        max_dist_err = float(np.max(np.abs(ref_d - pgr_d)))
        max_cls_err = float(np.max(np.abs(ref_s - pgr_s)))
        report["max_abs_dist_err"] = max_dist_err
        report["max_abs_cls_err"] = max_cls_err
        if max_dist_err > 1e-4 or max_cls_err > 1e-4:
            raise AssertionError(f"COR-PGR equivalence check failed: dist_err={max_dist_err}, cls_err={max_cls_err}")

    return report
