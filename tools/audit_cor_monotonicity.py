# -*- coding: utf-8 -*-
"""Full-validation COR monotonicity audit CLI.

Measures adjacent ordinal probability inversions Delta = max(0, p_{k+1} - p_k)
across all anchors and foreground confidence tiers (conf >= 0.10, 0.25, 0.50).
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import onnx
from onnx import TensorProto, helper as H
import onnxruntime as ort

from edgeaero.trc import letterbox_rgb_nchw


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit COR monotonicity across a validation image directory.")
    p.add_argument("--onnx", type=str, required=True, help="Path to COR ONNX model containing Sigmoid probabilities.")
    p.add_argument("--val-dir", type=str, required=True, help="Directory of validation images (*.jpg / *.png).")
    p.add_argument("--prob-tensor", type=str, default="/model.23/dfl/Sigmoid_output_0",
                   help="ONNX tensor name of the 4x15xA Sigmoid probability map.")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--thresholds", type=int, default=15)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out-json", type=str, default="cor_monotonicity_audit.json")
    return p.parse_args()


def main():
    args = parse_args()
    val_dir = Path(args.val_dir)
    imgs = sorted(list(val_dir.glob("*.jpg")) + list(val_dir.glob("*.png")))
    if not imgs:
        raise FileNotFoundError(f"No .jpg/.png images found in {val_dir}")

    model = onnx.load(str(args.onnx))
    probe = copy.deepcopy(model)
    probe.graph.output.append(H.make_tensor_value_info(args.prob_tensor, TensorProto.FLOAT, None))

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads
    sess = ort.InferenceSession(probe.SerializeToString(), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    deltas = [0.0, 1e-4, 1e-3, 1e-2, 5e-2, 1e-1]
    groups = ("all_anchors", "fg_conf_ge_010", "fg_conf_ge_025", "fg_conf_ge_050")
    stats = {
        g: {
            "total_pairs": 0,
            "sum_viol": 0.0,
            "max_viol": 0.0,
            "cnt": {str(t): 0 for t in deltas},
            "edges_gt_001": 0,
            "edges_gt_005": 0,
            "total_edges": 0,
        }
        for g in groups
    }

    fg025_samples = []
    recon_max_err = 0.0
    k = args.thresholds
    t0 = time.time()

    for idx, img_p in enumerate(imgs):
        x = letterbox_rgb_nchw(img_p, args.imgsz)
        dists, scores, prob_raw = sess.run(None, {in_name: x})
        a = dists.shape[-1]

        if prob_raw.shape == (1, 4, k, a):
            p = prob_raw[0]
        elif prob_raw.shape == (1, k, 4, a):
            p = np.transpose(prob_raw[0], (1, 0, 2))
        elif prob_raw.shape == (1, 4 * k, a):
            p = prob_raw[0].reshape(4, k, a)
        elif prob_raw.shape == (1, 4, a, k):
            p = np.transpose(prob_raw[0], (0, 2, 1))
        else:
            raise RuntimeError(f"Unexpected probability tensor shape: {prob_raw.shape}")

        recon_max_err = max(recon_max_err, float(np.max(np.abs(p.sum(axis=1) - dists[0]))))
        max_sc = scores[0].max(axis=0)
        diff = np.maximum(0.0, p[:, 1:, :] - p[:, :-1, :])  # (4, k-1, a)

        masks = [
            ("all_anchors", None),
            ("fg_conf_ge_010", max_sc >= 0.10),
            ("fg_conf_ge_025", max_sc >= 0.25),
            ("fg_conf_ge_050", max_sc >= 0.50),
        ]
        for g, mask in masks:
            sub = diff if mask is None else diff[:, :, mask]
            if sub.size == 0:
                continue
            st = stats[g]
            st["total_pairs"] += int(sub.size)
            st["sum_viol"] += float(sub.sum())
            st["max_viol"] = max(st["max_viol"], float(sub.max()))
            for thr in deltas:
                st["cnt"][str(thr)] += int((sub > thr).sum())
            edge_max = sub.max(axis=1)
            st["total_edges"] += int(edge_max.size)
            st["edges_gt_001"] += int((edge_max > 0.01).sum())
            st["edges_gt_005"] += int((edge_max > 0.05).sum())
            if g == "fg_conf_ge_025":
                fg025_samples.append(sub.ravel())

        if (idx + 1) % 100 == 0 or (idx + 1) == len(imgs):
            print(f"[{idx + 1}/{len(imgs)}] elapsed={time.time() - t0:.1f}s recon_max_err={recon_max_err:.3e}", flush=True)

    out_groups = {}
    for g, st in stats.items():
        tp = max(1, st["total_pairs"])
        te = max(1, st["total_edges"])
        out_groups[g] = {
            "total_pairs": st["total_pairs"],
            "total_edges": st["total_edges"],
            "mean_violation": st["sum_viol"] / tp,
            "max_violation": st["max_viol"],
            "pair_violation_pct_by_threshold": {f">{t}": 100.0 * st["cnt"][str(t)] / tp for t in deltas},
            "edge_pct_max_viol_gt_001": 100.0 * st["edges_gt_001"] / te,
            "edge_pct_max_viol_gt_005": 100.0 * st["edges_gt_005"] / te,
        }

    fg025_all = np.concatenate(fg025_samples) if fg025_samples else np.array([0.0], dtype=np.float32)
    report = {
        "onnx": str(args.onnx),
        "val_images": len(imgs),
        "recon_max_abs_err": recon_max_err,
        "fg025_percentiles": {
            "p95": float(np.percentile(fg025_all, 95)),
            "p99": float(np.percentile(fg025_all, 99)),
            "p99_9": float(np.percentile(fg025_all, 99.9)),
            "max": float(fg025_all.max()),
        },
        "groups": out_groups,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[AUDIT] Saved report to {out_path}")


if __name__ == "__main__":
    main()
