# -*- coding: utf-8 -*-
"""Stage 3 CLI: Export a trained EdgeAero-YOLO checkpoint to a COR-PGR ONNX graph.

Supports two workflows:
  1. Direct PyTorch checkpoint (.pt) -> COR-PGR ONNX + algebraic equivalence check.
  2. Post-export naive COR ONNX (.onnx) -> COR-PGR ONNX graph refactoring + ORT audit.

Examples:
  python tools/export_pgr_onnx.py --weights runs/edgeaero/SCB_COR_img640_s42/weights/best.pt --out edgeaero_pgr_640.onnx --imgsz 640
  python tools/export_pgr_onnx.py --src-onnx cor_naive_640.onnx --out edgeaero_pgr_640.onnx --imgsz 640 --nc 10
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import onnx
import onnxruntime as ort
import torch

# Ensure custom modules are importable when torch.load unpickles checkpoints
import edgeaero  # noqa: F401
from edgeaero.pgr import PGRDetectWrapper, RKNNTwoOutputWrapper, refactor_cor_onnx_to_pgr


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export EdgeAero-YOLO to zero-retrain COR-PGR ONNX.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--weights", type=str, help="Path to trained PyTorch checkpoint (.pt).")
    src.add_argument("--src-onnx", type=str, help="Path to naive COR ONNX graph (.onnx) to refactor.")
    p.add_argument("--out", type=str, required=True, help="Output COR-PGR ONNX path.")
    p.add_argument("--imgsz", type=int, default=640, help="Square export resolution (e.g., 640 or 1024).")
    p.add_argument("--nc", type=int, default=10, help="Number of classes (used with --src-onnx).")
    p.add_argument("--thresholds", type=int, default=15, help="Ordinal threshold count K (default: 15).")
    p.add_argument("--opset", type=int, default=12, help="ONNX opset version (default: 12 for RKNN Toolkit2).")
    p.add_argument("--no-verify", action="store_true", help="Skip ONNX Runtime numerical equivalence check.")
    return p.parse_args()


def export_from_pt(args: argparse.Namespace):
    from ultralytics import YOLO

    yolo = YOLO(args.weights)
    base_model = yolo.model.cpu().float().eval()
    pgr_wrapper = PGRDetectWrapper(base_model, thresholds=args.thresholds, fuse=True).eval()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, args.imgsz, args.imgsz)

    with torch.no_grad():
        d_pgr, s_pgr = pgr_wrapper(dummy)

    torch.onnx.export(
        pgr_wrapper,
        dummy,
        str(out_path),
        opset_version=args.opset,
        input_names=["images"],
        output_names=["distances", "scores"],
        do_constant_folding=True,
    )
    g = onnx.load(str(out_path))
    onnx.checker.check_model(g)
    forbidden = [n.op_type for n in g.graph.node if n.op_type in ("Softmax", "Transpose", "ReduceSum")]
    if forbidden:
        raise RuntimeError(f"Exported COR-PGR graph contains forbidden ops: {set(forbidden)}")

    report = {
        "weights": str(args.weights),
        "out_onnx": str(out_path),
        "imgsz": args.imgsz,
        "distances_shape": list(d_pgr.shape),
        "scores_shape": list(s_pgr.shape),
        "forbidden_ops": 0,
    }

    if not args.no_verify:
        ref_wrapper = RKNNTwoOutputWrapper(base_model).eval()
        with torch.no_grad():
            d_ref, s_ref = ref_wrapper(dummy)
        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        ort_d, ort_s = sess.run(None, {"images": dummy.numpy()})
        dist_err = float(np.max(np.abs(d_ref.numpy() - ort_d)))
        cls_err = float(np.max(np.abs(s_ref.numpy() - ort_s)))
        report["max_abs_dist_err"] = dist_err
        report["max_abs_cls_err"] = cls_err
        assert dist_err < 1e-4 and cls_err < 1e-4, f"Equivalence check failed: {dist_err}, {cls_err}"

    print(json.dumps(report, indent=2))


def main():
    args = parse_args()
    if args.weights:
        export_from_pt(args)
    else:
        report = refactor_cor_onnx_to_pgr(
            src_onnx=args.src_onnx,
            dst_onnx=args.out,
            imgsz=args.imgsz,
            num_classes=args.nc,
            thresholds=args.thresholds,
            verify=not args.no_verify,
        )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
