# -*- coding: utf-8 -*-
"""Stage 4 CLI: Tail-Aware Regression Calibration (TRC) + RKNN Toolkit2 INT8 Compilation.

Workflow:
  1. Estimates quantile bounds [Q_{1-tau}, Q_tau] (default tau=0.999) strictly over
     training-set calibration images for the 4 high-resolution P3/P4 regression tensors.
  2. Compiles the COR-PGR ONNX model with `disable_rules=['fuse_align_conv_backward']`
     (Compiler Backward-Fusion Guard) via RKNN Toolkit2 hybrid_quantization_step1/step2.
  3. Patches ONLY the four P3/P4 regression activation ranges in `.quantization.cfg`
     and exports the final asymmetric INT8 `.rknn` binary.

Note: Requires `rknn-toolkit2` (tested on v2.3.2) on the x86_64 compilation host.
Pass `--bounds-only` to run Step 1 without `rknn-toolkit2` installed.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edgeaero.trc import estimate_trc_bounds_onnx, patch_rknn_quant_cfg


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compile COR-PGR ONNX to INT8 RKNN with Stage-4 TRC.")
    p.add_argument("--onnx", type=str, required=True, help="Input COR-PGR ONNX model.")
    p.add_argument("--calib-list", type=str, required=True,
                   help="Text file listing training calibration image paths (one per line, e.g. 200 images).")
    p.add_argument("--out-rknn", type=str, default="edgeaero_trc_int8.rknn", help="Output .rknn path.")
    p.add_argument("--out-bounds", type=str, default="trc_bounds.json", help="Path to save estimated TRC bounds JSON.")
    p.add_argument("--target", type=str, default="rk3576", choices=["rk3568", "rk3576", "rk3588"],
                   help="Target Rockchip NPU platform.")
    p.add_argument("--imgsz", type=int, default=640, help="Square detector input resolution.")
    p.add_argument("--tau", type=float, default=0.999, help="TRC upper quantile (frozen default: 0.999).")
    p.add_argument("--bounds-only", action="store_true",
                   help="Only estimate and save TRC bounds JSON (does not require rknn-toolkit2).")
    p.add_argument("--work-dir", type=str, default="work_rknn_trc", help="Temporary workspace for step1/step2 files.")
    return p.parse_args()


def main():
    args = parse_args()
    calib_file = Path(args.calib_list)
    calib_images = [line.strip() for line in calib_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not calib_images:
        raise ValueError(f"No calibration image paths found in {calib_file}")

    print(f"[TRC] Estimating tau={args.tau} bounds from {len(calib_images)} training images...", flush=True)
    bounds = estimate_trc_bounds_onnx(
        onnx_path=args.onnx,
        calib_images=calib_images,
        imgsz=args.imgsz,
        tau=args.tau,
    )
    out_bounds = Path(args.out_bounds)
    out_bounds.parent.mkdir(parents=True, exist_ok=True)
    out_bounds.write_text(json.dumps({"tau": args.tau, "imgsz": args.imgsz, "four_tensor_ranges": bounds}, indent=2),
                          encoding="utf-8")
    print(f"[TRC] Saved bounds to {out_bounds}:")
    print(json.dumps(bounds, indent=2), flush=True)

    if args.bounds_only:
        return

    try:
        from rknn.api import RKNN
    except ImportError as exc:
        raise ImportError(
            "rknn-toolkit2 is required for .rknn compilation. Run with --bounds-only to inspect TRC bounds without RKNN."
        ) from exc

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.onnx).stem
    model_cfg = work_dir / f"{stem}.model"
    data_cfg = work_dir / f"{stem}.data"
    quant_cfg = work_dir / f"{stem}.quantization.cfg"

    rknn = RKNN(verbose=False)
    rknn.config(
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        target_platform=args.target,
        quantized_dtype="asymmetric_quantized-8",
        quantized_algorithm="normal",
        # Stage-3 Compiler Backward-Fusion Guard: prevents illegal folding of frozen W_fix into P3 head conv
        disable_rules=["fuse_align_conv_backward"],
    )
    assert rknn.load_onnx(model=str(args.onnx)) == 0, "load_onnx failed"
    assert rknn.hybrid_quantization_step1(dataset=str(calib_file), proposal=False, custom_quantize_layers=None) == 0

    # Move generated step1 artifacts into work_dir if created in cwd
    for suffix, target_p in [(".model", model_cfg), (".data", data_cfg), (".quantization.cfg", quant_cfg)]:
        cwd_p = Path(f"{stem}{suffix}")
        if cwd_p.exists() and cwd_p.resolve() != target_p.resolve():
            cwd_p.replace(target_p)

    _, n_patched = patch_rknn_quant_cfg(quant_cfg, bounds)
    print(f"[TRC] Patched {n_patched} regression activation range(s) in {quant_cfg}", flush=True)

    assert rknn.hybrid_quantization_step2(
        model_input=str(model_cfg),
        data_input=str(data_cfg),
        model_quantization_cfg=str(quant_cfg),
    ) == 0, "hybrid_quantization_step2 failed"

    out_rknn = Path(args.out_rknn)
    out_rknn.parent.mkdir(parents=True, exist_ok=True)
    assert rknn.export_rknn(str(out_rknn)) == 0, "export_rknn failed"
    rknn.release()
    print(f"[RKNN] Successfully exported TRC INT8 model: {out_rknn}")


if __name__ == "__main__":
    main()
