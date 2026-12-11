# -*- coding: utf-8 -*-
"""Automated unit tests verifying EdgeAero-YOLO Stages 1-4 and zero-copy NEON preprocessing."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from edgeaero.scb import (
    SharedContextBlock,
    SEAttention,
    ECAAttention,
    CBAMAttention,
    CoordAttention,
)
from edgeaero.cor import (
    ordinal_targets,
    coral_integer_targets,
    OrdinalExpectation,
    CORALOrdinalConv,
)
from edgeaero.pgr import make_fixed_sum_weight
from edgeaero.pipeline import FastLetterboxPool, reference_letterbox_nhwc


def test_stage1_scb_and_baselines():
    x = torch.randn(2, 128, 20, 20)
    scb = SharedContextBlock(128, ratio=0.5).eval()
    y = scb(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    assert scb.hidden_channels == 64 and scb.hidden_channels % 8 == 0

    for cls in (SEAttention, ECAAttention, CBAMAttention, CoordAttention):
        m = cls(128).eval()
        out = m(x)
        assert out.shape == x.shape and torch.isfinite(out).all()


def test_stage2_cor_and_coral_targets():
    d = torch.tensor([0.0, 0.001, 0.25, 1.0, 1.5, 7.25, 14.99, 15.0, 16.0])
    t = ordinal_targets(d, thresholds=15)
    assert torch.allclose(t.sum(-1), d.clamp(0, 15), atol=1e-6), "Exact continuous reconstruction failed"
    assert torch.all(t[..., 1:] <= t[..., :-1]), "Target monotonicity failed"

    y_int = coral_integer_targets(d, thresholds=15)
    assert set(y_int.unique().tolist()).issubset({0.0, 1.0})

    logits = torch.randn(2, 60, 17, requires_grad=True)
    decoded = OrdinalExpectation(15)(logits)
    assert decoded.shape == (2, 4, 17) and torch.all((decoded >= 0) & (decoded <= 15))
    decoded.sum().backward()
    assert torch.isfinite(logits.grad).all() and (logits.grad.abs() > 0).all()

    # Verify CORAL replicated folding is algebraically identical to shared projection + bias
    coral_conv = CORALOrdinalConv(64, sides=4, thresholds=15).eval()
    rep_conv = coral_conv.to_replicated_conv2d().eval()
    feat = torch.randn(1, 64, 8, 8)
    with torch.no_grad():
        err = (coral_conv(feat) - rep_conv(feat)).abs().max().item()
    assert err < 1e-5, f"CORAL replicated conv mismatch: {err}"


def test_stage3_pgr_algebraic_equivalence():
    w_fix = torch.from_numpy(make_fixed_sum_weight(4, 15))
    assert w_fix.shape == (4, 60, 1, 1)
    assert torch.all(w_fix.sum(dim=1) == 15.0) and torch.all(w_fix.sum(dim=0) == 1.0)

    # Verify per-scale NCHW Sigmoid -> 1x1 W_fix -> concat matches naive concat -> reshape -> sum
    scales = [torch.randn(1, 60, n, n) for n in (80, 40, 20)]
    naive_cat = torch.cat([s.reshape(1, 60, -1) for s in scales], dim=2)
    d_naive = OrdinalExpectation(15)(naive_cat)

    pgr_parts = [F.conv2d(torch.sigmoid(s), w_fix).reshape(1, 4, -1) for s in scales]
    d_pgr = torch.cat(pgr_parts, dim=2)

    max_err = (d_naive - d_pgr).abs().max().item()
    assert max_err < 1e-5, f"COR-PGR equivalence failed: {max_err}"


def test_zero_copy_neon_letterbox_bit_exact():
    try:
        import cv2  # noqa: F401
    except ImportError:
        print("[SKIP] cv2 not installed; skipping letterbox test")
        return

    rng = np.random.default_rng(42)
    pool = FastLetterboxPool(src_h=1080, src_w=1920, img_size=640, pool_size=3)
    for _ in range(5):
        frm = rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
        out_fast = pool.process(frm)
        out_ref = reference_letterbox_nhwc(frm, img_size=640)
        assert np.array_equal(out_fast, out_ref), "FastLetterboxPool is not bit-exact with reference!"


def test_jetson_trt_helpers():
    from tools.bench_jetson_trt import parse_trtexec_output, preprocess_nchw_fp32

    sample_log = """
    [I] Throughput: 273.712 qps
    [I] Latency: min = 4.02 ms, max = 4.30 ms, mean = 4.088 ms, median = 4.083 ms, percentile(95%) = 4.118 ms
    [I] GPU Compute Time: min = 3.60 ms, max = 3.80 ms, mean = 3.649 ms, median = 3.647 ms
    """
    parsed = parse_trtexec_output(sample_log)
    assert abs(parsed["throughput_qps"] - 273.712) < 1e-6
    assert abs(parsed["gpu_compute_mean_ms"] - 3.649) < 1e-6
    assert abs(parsed["gpu_compute_median_ms"] - 3.647) < 1e-6
    assert abs(parsed["host_latency_mean_ms"] - 4.088) < 1e-6
    assert abs(parsed["host_latency_p95_ms"] - 4.118) < 1e-6

    try:
        import cv2  # noqa: F401
    except ImportError:
        return
    dummy = np.zeros((1080, 1920, 3), dtype=np.uint8)
    tensor = preprocess_nchw_fp32(dummy, imgsz=640)
    assert tensor.shape == (1, 3, 640, 640) and tensor.dtype == np.float32
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0


if __name__ == "__main__":
    test_stage1_scb_and_baselines()
    test_stage2_cor_and_coral_targets()
    test_stage3_pgr_algebraic_equivalence()
    test_zero_copy_neon_letterbox_bit_exact()
    test_jetson_trt_helpers()
    print("ALL_EDGEAERO_UNIT_TESTS_PASSED")
