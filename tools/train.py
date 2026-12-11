# -*- coding: utf-8 -*-
"""Unified training CLI for EdgeAero-YOLO and controlled mechanism ablations.

Examples:
  # Train EdgeAero-YOLO (SCB + COR) on VisDrone at 640x640
  python tools/train.py --data configs/dataset_example.yaml --weights yolo11n.pt --epochs 200 --imgsz 640 --batch 8 --nbs 64 --seed 42

  # Stage-P5 attention strong-control ablation (C2PSA / SE / ECA / CBAM / CoordAtt / SCB)
  python tools/train.py --data configs/dataset_example.yaml --weights yolo11n.pt --variant CoordAtt --head DFL --epochs 100 --batch 16

  # Head mechanism ablation on matched SCB trunk (DFL / DIRECT / COR / CORAL_INT / CORAL_FRAC)
  python tools/train.py --data configs/dataset_example.yaml --weights yolo11n.pt --variant SCB --head CORAL_FRAC --epochs 150 --batch 8
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml
from ultralytics.models.yolo.detect import DetectionTrainer

from edgeaero.builder import build_attention_variant, build_edgeaero_yolo


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train EdgeAero-YOLO or controlled ablation variants.")
    p.add_argument("--data", type=str, required=True, help="Path to YOLO dataset YAML.")
    p.add_argument("--weights", type=str, default="yolo11n.pt", help="Pretrained YOLO11n checkpoint path.")
    p.add_argument("--variant", type=str, default="SCB", choices=["C2PSA", "SE", "ECA", "CBAM", "CoordAtt", "SCB"],
                   help="Stage-P5 context/attention variant.")
    p.add_argument("--head", type=str, default="COR", choices=["DFL", "DIRECT", "COR", "CORAL_INT", "CORAL_FRAC"],
                   help="Regression head formulation.")
    p.add_argument("--thresholds", type=int, default=15, help="Number of ordinal thresholds K (default: 15).")
    p.add_argument("--monotonic-gain", type=float, default=0.1, help="Soft monotonicity penalty weight lambda_m.")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--nbs", type=int, default=64, help="Nominal batch size for gradient accumulation.")
    p.add_argument("--lr0", type=float, default=0.01)
    p.add_argument("--close-mosaic", type=int, default=10)
    p.add_argument("--optimizer", type=str, default="MuSGD")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--project", type=str, default="runs/edgeaero")
    p.add_argument("--name", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    data_cfg = yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))
    names = data_cfg["names"]
    nc = len(names) if isinstance(names, (list, dict)) else int(data_cfg["nc"])

    if args.variant.upper() == "SCB":
        model = build_edgeaero_yolo(
            pretrained_weights=args.weights,
            nc=nc,
            names=names,
            head_mode=args.head,
            thresholds=args.thresholds,
            monotonic_gain=args.monotonic_gain,
            seed=args.seed,
        )
    else:
        if args.head.upper() != "DFL":
            raise ValueError("Non-SCB attention variants use the matched DFL head for controlled P5 ablation.")
        model = build_attention_variant(
            pretrained_weights=args.weights,
            variant=args.variant,
            nc=nc,
            names=names,
            seed=args.seed,
        )

    run_name = args.name or f"{args.variant}_{args.head}_img{args.imgsz}_s{args.seed}"

    class EdgeAeroTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            return model

    overrides = {
        "model": args.weights,
        "data": str(Path(args.data).resolve()),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "nbs": args.nbs,
        "optimizer": args.optimizer,
        "lr0": args.lr0,
        "close_mosaic": args.close_mosaic,
        "seed": args.seed,
        "deterministic": True,
        "device": args.device,
        "workers": args.workers,
        "project": args.project,
        "name": run_name,
        "exist_ok": True,
    }
    trainer = EdgeAeroTrainer(overrides=overrides)
    trainer.train()


if __name__ == "__main__":
    main()
