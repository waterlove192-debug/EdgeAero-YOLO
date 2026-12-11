# -*- coding: utf-8 -*-
"""Stage 4: Tail-Aware Regression Calibration (TRC).

Estimates quantile clipping bounds [Q_{1-tau}, Q_tau] exclusively from training-set
calibration images for the four high-resolution P3/P4 regression feature tensors
(cv2.{0,1}.{0,1} post-SiLU activations), suppressing background outlier spikes under
asymmetric INT8 PTQ without touching validation or test sets.
"""

import copy
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image


# Default substrings matching the 4 high-resolution P3/P4 regression SiLU outputs in YOLO11n Detect
DEFAULT_TRC_PATTERNS: Tuple[str, ...] = (
    "cv2.0/cv2.0.0/act/Mul_output_0",
    "cv2.0/cv2.0.1/act/Mul_output_0",
    "cv2.1/cv2.1.0/act/Mul_output_0",
    "cv2.1/cv2.1.1/act/Mul_output_0",
)


def letterbox_rgb_nchw(img_path: Union[str, Path], imgsz: int = 640) -> np.ndarray:
    """Standard float32 NCHW [0, 1] letterbox matching YOLO training/calibration."""
    im = Image.open(img_path).convert("RGB")
    w0, h0 = im.size
    r = min(imgsz / w0, imgsz / h0)
    nw, nh = int(round(w0 * r)), int(round(h0 * r))
    if (w0, h0) != (nw, nh):
        im = im.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (imgsz, imgsz), (114, 114, 114))
    dw, dh = (imgsz - nw) // 2, (imgsz - nh) // 2
    canvas.paste(im, (dw, dh))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))[None, ...]


def find_trc_tensors(onnx_model, patterns: Sequence[str] = DEFAULT_TRC_PATTERNS) -> List[str]:
    """Locate the target high-resolution regression activation tensor names in an ONNX graph."""
    all_outputs: List[str] = []
    for node in onnx_model.graph.node:
        for out in node.output:
            if out:
                all_outputs.append(out)
    matched: List[str] = []
    for pat in patterns:
        hits = [name for name in all_outputs if pat in name]
        if not hits:
            raise KeyError(f"TRC target tensor pattern not found in ONNX graph: {pat!r}")
        matched.append(hits[0])
    return matched


def estimate_trc_bounds_onnx(
    onnx_path: Union[str, Path],
    calib_images: Iterable[Union[str, Path]],
    imgsz: int = 640,
    tau: float = 0.999,
    patterns: Sequence[str] = DEFAULT_TRC_PATTERNS,
    num_threads: int = 4,
    reservoir_per_image: int = 65536,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Compute exact (or bounded-memory) [Q_{1-tau}, Q_tau] bounds over training calibration images.

    Args:
        onnx_path: Path to exported COR-PGR ONNX model.
        calib_images: Sequence of training-set image paths (e.g., 200 training images).
        imgsz: Square detector input resolution (e.g., 640 or 1024).
        tau: Upper quantile level (default 0.999 as frozen in EdgeAero-YOLO).
        patterns: Substrings identifying the four P3/P4 regression tensors.
        num_threads: ONNX Runtime intra-op CPU threads.
        reservoir_per_image: Max elements sampled per image per tensor (0 = keep all elements).
        seed: RNG seed for deterministic sampling if reservoir_per_image > 0.

    Returns:
        Dict mapping ONNX tensor name -> {"min": float, "max": float}.
    """
    import onnx
    from onnx import TensorProto, helper as H
    import onnxruntime as ort

    if not (0.5 < tau < 1.0):
        raise ValueError(f"tau must be in (0.5, 1.0), got {tau}")

    model = onnx.load(str(onnx_path))
    target_names = find_trc_tensors(model, patterns=patterns)

    probe = copy.deepcopy(model)
    existing_outs = {o.name for o in probe.graph.output}
    for name in target_names:
        if name not in existing_outs:
            probe.graph.output.append(H.make_tensor_value_info(name, TensorProto.FLOAT, None))

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    sess = ort.InferenceSession(probe.SerializeToString(), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    rng = np.random.default_rng(seed)
    buffers: Dict[str, List[np.ndarray]] = {name: [] for name in target_names}

    img_list = [Path(p) for p in calib_images]
    if not img_list:
        raise ValueError("calib_images must be non-empty.")

    for img_p in img_list:
        x = letterbox_rgb_nchw(img_p, imgsz=imgsz)
        outs = sess.run(target_names, {in_name: x})
        for name, arr in zip(target_names, outs):
            flat = arr.reshape(-1)
            if reservoir_per_image > 0 and flat.size > reservoir_per_image:
                idx = rng.choice(flat.size, size=reservoir_per_image, replace=False)
                flat = flat[idx]
            buffers[name].append(flat.astype(np.float32, copy=False))

    bounds: Dict[str, Dict[str, float]] = {}
    for name in target_names:
        all_vals = np.concatenate(buffers[name], axis=0)
        q_lo = float(np.quantile(all_vals, 1.0 - tau))
        q_hi = float(np.quantile(all_vals, tau))
        bounds[name] = {"min": round(q_lo, 7), "max": round(q_hi, 6)}
    return bounds


def patch_rknn_quant_cfg(
    cfg_path: Union[str, Path],
    trc_bounds: Dict[str, Dict[str, float]],
    out_cfg_path: Optional[Union[str, Path]] = None,
) -> Tuple[Path, int]:
    """Patch an RKNN Toolkit2 hybrid_quantization_step1 `.quantization.cfg` YAML file with TRC bounds.

    Replaces only `min_value` / `max_value` for the four P3/P4 regression tensors while leaving
    all other layers untouched.
    """
    import yaml

    cfg_path = Path(cfg_path)
    out_path = Path(out_cfg_path) if out_cfg_path is not None else cfg_path
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    qparams = cfg.get("quantize_parameters", {})

    patched = 0
    for tensor_name, rng_dict in trc_bounds.items():
        # RKNN cfg keys may include or omit a leading '@' or suffix; match exact or substring
        candidates = [k for k in qparams.keys() if k == tensor_name or tensor_name in k]
        for key in candidates:
            entry = qparams[key]
            if isinstance(entry, dict) and "min_value" in entry and "max_value" in entry:
                entry["min_value"] = [float(rng_dict["min"])] if isinstance(entry["min_value"], list) else float(rng_dict["min"])
                entry["max_value"] = [float(rng_dict["max"])] if isinstance(entry["max_value"], list) else float(rng_dict["max"])
                patched += 1

    out_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out_path, patched
