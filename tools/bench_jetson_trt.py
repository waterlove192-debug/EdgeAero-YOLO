# -*- coding: utf-8 -*-
"""Jetson Orin NX TensorRT FP16 / INT8 engine builder and latency benchmark.

Reproduces the Jetson Orin NX (JetPack 6 / L4T R36.5, TensorRT 10.3.0, MAXN mode)
evaluation protocol for YOLO11n, SCB-only ablation, and EdgeAero-YOLO:
  1. FP16 build and `trtexec` benchmarking (1x3x640x640, 20 warmups, 300 iterations, --useSpinWait).
  2. Independent per-model INT8 entropy calibration (200 training images, RGB NCHW / 255.0)
     followed by `trtexec` benchmarking on the serialized INT8 engine.

Important:
  Always generate a dedicated INT8 calibration cache per model architecture. Reusing a
  baseline calibration cache across modified architectures (e.g., SCB / COR-PGR) can cause
  TensorRT calibration mismatches or build failures.

Requires NVIDIA TensorRT (`tensorrt`, `trtexec`) and `pycuda` (for INT8 calibration)
on the target Jetson device.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def preprocess_nchw_fp32(bgr_image: np.ndarray, imgsz: int = 640) -> np.ndarray:
    """Letterbox BGR uint8 image to RGB float32 NCHW in [0, 1] matching YOLO evaluation."""
    import cv2

    h, w = bgr_image.shape[:2]
    scale = min(imgsz / h, imgsz / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(bgr_image, (nw, nh), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    top = (imgsz - nh) // 2
    left = (imgsz - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return np.ascontiguousarray(chw[None, ...])


def load_image_paths(calib_list: Path, limit: Optional[int] = None) -> List[Path]:
    """Read calibration image paths (one per line) from a text file."""
    lines = [
        ln.strip()
        for ln in calib_list.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    paths = [Path(ln) for ln in lines]
    if limit is not None and limit > 0:
        paths = paths[:limit]
    return paths


def parse_trtexec_output(log_text: str) -> Dict[str, Optional[float]]:
    """Extract GPU Compute, Host Latency, and Throughput (QPS) metrics from `trtexec` stdout."""

    def _find_float(pattern: str) -> Optional[float]:
        m = re.search(pattern, log_text)
        return float(m.group(1)) if m else None

    return {
        "throughput_qps": _find_float(r"Throughput:\s*([0-9]+(?:\.[0-9]+)?)\s*qps"),
        "gpu_compute_mean_ms": _find_float(r"GPU Compute Time:.*?mean\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms"),
        "gpu_compute_median_ms": _find_float(r"GPU Compute Time:.*?median\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms"),
        "host_latency_mean_ms": _find_float(r"Latency:.*?mean\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms"),
        "host_latency_median_ms": _find_float(r"Latency:.*?median\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms"),
        "host_latency_p95_ms": _find_float(r"Latency:.*?percentile\(95%\)\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms"),
    }


def build_int8_engine_with_entropy_calibrator(
    onnx_path: Path,
    engine_path: Path,
    calib_list: Path,
    cache_path: Path,
    imgsz: int = 640,
    num_calib: int = 200,
    workspace_mb: int = 2048,
) -> None:
    """Build a model-specific TensorRT INT8 engine using IInt8EntropyCalibrator2."""
    import cv2
    import pycuda.autoinit  # noqa: F401
    import pycuda.driver as cuda
    import tensorrt as trt

    image_paths = load_image_paths(calib_list, limit=num_calib)
    if not image_paths:
        raise ValueError(f"No calibration images found in {calib_list}")

    class _EntropyCalibrator(trt.IInt8EntropyCalibrator2):
        def __init__(self):
            super().__init__()
            self.index = 0
            self.batch_shape = (1, 3, imgsz, imgsz)
            self.nbytes = int(np.prod(self.batch_shape)) * np.dtype(np.float32).itemsize
            self.device_input = cuda.mem_alloc(self.nbytes)

        def get_batch_size(self) -> int:
            return 1

        def get_batch(self, _names):
            if self.index >= len(image_paths):
                return None
            img_p = image_paths[self.index]
            self.index += 1
            bgr = cv2.imread(str(img_p))
            if bgr is None:
                raise FileNotFoundError(f"Failed to read calibration image: {img_p}")
            batch = preprocess_nchw_fp32(bgr, imgsz=imgsz)
            cuda.memcpy_htod(self.device_input, batch)
            return [int(self.device_input)]

        def read_calibration_cache(self):
            if cache_path.exists():
                return cache_path.read_bytes()
            return None

        def write_calibration_cache(self, cache):
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(cache)

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    if not parser.parse(onnx_path.read_bytes()):
        errs = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"ONNX parse failed for {onnx_path}:\n{errs}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * (1 << 20))
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.INT8)
    config.int8_calibrator = _EntropyCalibrator()

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT INT8 build failed for {onnx_path}")

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(serialized))


def run_trtexec(
    trtexec_bin: str,
    onnx_path: Optional[Path],
    engine_path: Path,
    precision: str,
    iterations: int = 300,
    warm_up_runs: int = 20,
    use_spin_wait: bool = True,
) -> Tuple[List[str], str]:
    """Invoke `trtexec` either to build+benchmark FP16 or benchmark a pre-built INT8 engine."""
    cmd = [trtexec_bin]
    if precision == "fp16":
        if onnx_path is None:
            raise ValueError("onnx_path is required for FP16 build+benchmark.")
        cmd += [
            f"--onnx={onnx_path}",
            f"--saveEngine={engine_path}",
            "--fp16",
        ]
    else:
        cmd += [f"--loadEngine={engine_path}"]

    # Note: trtexec uses --warmUp in milliseconds; warm_up_runs*10 ms covers >=20 warmups at ~4-6 ms/iter.
    cmd += [
        f"--iterations={iterations}",
        f"--warmUp={max(200, warm_up_runs * 10)}",
        "--duration=0",
    ]
    if use_spin_wait:
        cmd.append("--useSpinWait")

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"trtexec failed (rc={proc.returncode}):\n{proc.stdout[-2000:]}")
    return cmd, proc.stdout


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Jetson Orin NX TensorRT FP16 / INT8 benchmark for EdgeAero-YOLO.")
    p.add_argument("--onnx", type=str, required=True, help="Path to exported ONNX model (e.g., edgeaero_pgr_640.onnx).")
    p.add_argument("--precision", type=str, choices=["fp16", "int8"], default="int8", help="Target TensorRT precision.")
    p.add_argument("--imgsz", type=int, default=640, help="Square input resolution (default: 640).")
    p.add_argument(
        "--calib-list",
        type=str,
        default=None,
        help="Text file listing 200 training calibration image paths (required for --precision int8).",
    )
    p.add_argument("--num-calib", type=int, default=200, help="Number of calibration images (default: 200).")
    p.add_argument("--out-dir", type=str, default="jetson_trt_out", help="Directory for engine, cache, logs, and JSON.")
    p.add_argument("--iterations", type=int, default=300, help="Timed trtexec inference iterations (default: 300).")
    p.add_argument("--warmup", type=int, default=20, help="Minimum warmup runs (default: 20).")
    p.add_argument("--workspace-mb", type=int, default=2048, help="TensorRT builder workspace limit in MB.")
    p.add_argument("--trtexec", type=str, default="/usr/src/tensorrt/bin/trtexec", help="Path to trtexec binary.")
    p.add_argument("--overwrite-cache", action="store_true", help="Regenerate model-specific INT8 calibration cache.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    onnx_path = Path(args.onnx)
    if not onnx_path.exists():
        raise FileNotFoundError(onnx_path)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{onnx_path.stem}_{args.precision}_{args.imgsz}"
    engine_path = out_dir / f"{stem}.engine"
    cache_path = out_dir / f"{stem}_entropy.cache"
    log_path = out_dir / f"{stem}_trtexec.log"
    json_path = out_dir / f"{stem}_summary.json"

    if args.precision == "int8":
        if not args.calib_list:
            raise ValueError("--calib-list is required when --precision int8 is selected.")
        if args.overwrite_cache and cache_path.exists():
            cache_path.unlink()
        print(f"[INFO] Building independent INT8 engine for {onnx_path.name} (cache={cache_path.name})...")
        build_int8_engine_with_entropy_calibrator(
            onnx_path=onnx_path,
            engine_path=engine_path,
            calib_list=Path(args.calib_list),
            cache_path=cache_path,
            imgsz=args.imgsz,
            num_calib=args.num_calib,
            workspace_mb=args.workspace_mb,
        )

    cmd, stdout = run_trtexec(
        trtexec_bin=args.trtexec,
        onnx_path=onnx_path if args.precision == "fp16" else None,
        engine_path=engine_path,
        precision=args.precision,
        iterations=args.iterations,
        warm_up_runs=args.warmup,
        use_spin_wait=True,
    )
    log_path.write_text(stdout, encoding="utf-8")

    metrics = parse_trtexec_output(stdout)
    summary = {
        "model": onnx_path.stem,
        "precision": args.precision,
        "imgsz": args.imgsz,
        "iterations": args.iterations,
        "warmup": args.warmup,
        "command": " ".join(cmd),
        "engine_path": str(engine_path),
        **metrics,
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
