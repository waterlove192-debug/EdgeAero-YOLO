# EdgeAero-YOLO

Official implementation of **EdgeAero-YOLO: Hardware–Compiler–Quantization Co-Design for Real-Time Energy-Efficient Aerial Object Detection on Consumer Edge NPUs**.

## Overview

Deploying INT8-quantized YOLO detectors on commercial embedded NPUs exposes distinct cross-generation bottlenecks:
- **Entry-level NPU (1 TOPS RK3568)**: Stage-P5 self-attention and DFL Softmax fall back to the host CPU, depressing NPU utilization to 38%–49% and causing super-linear energy scaling at high resolution ($1024^2$).
- **Dual-core NPU (6 TOPS RK3576)**: Even without CPU fallbacks, non-convolutional attention/Softmax kernels consume 23.5%–30.3% of NPU time, inflate internal DMA memory to 33.19 MB, and trigger a severe Softmax accuracy cliff once flattened anchor counts reach $A \ge 16{,}384$.

**EdgeAero-YOLO** resolves these bottlenecks through a four-stage hardware–compiler–quantization co-design chain paired with a bit-exact zero-copy ARM NEON video pipeline:

1. **Stage 1 — Shared-Projection Static Context Block (`edgeaero/scb.py`)**: Replaces stage-P5 `C2PSA` self-attention with a 9-operator pure additive-convolutional block aligned to 8-channel NPU vector lanes.
2. **Stage 2 — Continuous Ordinal Regression (`edgeaero/cor.py`)**: Replaces DFL Softmax with $K=15$ decoupled ordinal thresholds trained via continuous fractional survival targets and a soft monotonicity regularizer.
3. **Stage 3 — Zero-Retrain Per-Scale Graph Refactoring (`edgeaero/pgr.py`)**: Commutes elementwise Sigmoid and a frozen binary $1\times 1$ summation convolution $W_{\text{fix}}$ before cross-scale concatenation, paired with a compiler backward-fusion guard (`disable_rules=['fuse_align_conv_backward']`).
4. **Stage 4 — Tail-Aware Regression Calibration (`edgeaero/trc.py`)**: Clips heavy-tailed outliers exclusively on the four high-resolution P3/P4 regression tensors at $\tau=99.9\%$ estimated solely from 200 training calibration images.

---

## Key Results Summary

| Platform / Regime | Resolution | Metric | YOLO11n (Base) | EdgeAero-YOLO (Ours) | Improvement |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **RK3568** (1 TOPS NPU, INT8) | $640^2$ | Board Energy / Eff. | 468.8 mJ / 2.13 FPS/W | **232.8 mJ / 4.29 FPS/W** | **2.01× efficiency (-50.3% mJ)** |
| **RK3568** (1 TOPS NPU, INT8) | $1024^2$ | Board Energy / Eff. | 1592.1 mJ / 0.63 FPS/W | **611.7 mJ / 1.63 FPS/W** | **2.60× efficiency (-61.6% mJ)** |
| **RK3576** (6 TOPS NPU, INT8) | $1024^2$ | Dual-Core Lat. / DMA | 43.49 ms / 33.19 MB | **29.00 ms / 11.00 MB** | **1.50× faster, -66.9% DMA** |
| **RK3576** (1080P H.264 Stream) | $640^2$ | Unpaced / 30-FPS Soak | 53.67 FPS / 64.15% miss | **58.21 FPS / 99.84% on-time** | **P99 = 32.08 ms (30 min)** |
| **Jetson Orin NX** (TRT 10.3 FP16) | $640^2$ | GPU Compute / QPS | 5.44 ms / 183.8 QPS | **4.44 ms / 225.1 QPS** | **-18.3% latency (+22.5% QPS)** |
| **Jetson Orin NX** (TRT 10.3 INT8) | $640^2$ | GPU Compute / QPS | 4.78 ms / 209.2 QPS | **3.65 ms / 273.7 QPS** | **-23.6% latency (+30.9% QPS)** |

### Jetson Orin NX Cross-Architecture Comparison (TensorRT 10.3, `640×640`, MAXN)

Benchmarked on Jetson Orin NX (JetPack 6 / L4T R36.5, TensorRT 10.3.0, Compute Capability 8.7, MAXN mode, `trtexec` 20 warmups / 300 iterations with `--useSpinWait`). INT8 engines use independent per-model 200-image VisDrone training entropy calibration caches (never shared across architectures).

| Precision | Model | GPU Compute Mean (ms ↓) | GPU Compute Median (ms ↓) | Host Latency Mean (ms ↓) | Host P95 (ms ↓) | Throughput (QPS ↑) | vs. YOLO11n (GPU Lat. / QPS) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP16** | YOLO11n (Base) | 5.437 | 5.329 | 5.807 | 6.275 | 183.82 | Baseline |
| **FP16** | SCB Only (Abl.) | 5.215 | 5.195 | 5.542 | 5.534 | 191.68 | -4.1% / +4.3% |
| **FP16** | **EdgeAero-YOLO (Ours)** | **4.440** | **4.422** | **4.767** | **4.754** | **225.13** | **-18.3% / +22.5%** |
| **INT8** | YOLO11n (Base) | 4.778 | 4.713 | 5.216 | 5.185 | 209.17 | Baseline |
| **INT8** | SCB Only (Abl.) | 4.483 | 4.479 | 4.916 | 4.948 | 222.93 | -6.2% / +6.6% |
| **INT8** | **EdgeAero-YOLO (Ours)** | **3.649** | **3.647** | **4.088** | **4.118** | **273.71** | **-23.6% / +30.9%** |

---

## Repository Structure

```text
EdgeAero-YOLO/
├── edgeaero/                     # Core importable Python package
│   ├── scb.py                    # Stage 1: SharedContextBlock (SCB) & P5 attention baselines
│   ├── cor.py                    # Stage 2: Continuous Ordinal Regression (COR) & CORAL baselines
│   ├── pgr.py                    # Stage 3: Zero-retrain COR-PGR PyTorch wrapper & ONNX pass
│   ├── trc.py                    # Stage 4: Tail-Aware Regression Calibration (TRC)
│   ├── builder.py                # Unified EdgeAero-YOLO & ablation model builders
│   └── pipeline.py               # Zero-copy ARM NEON NHWC letterbox & seamless H.264 stream
├── tools/                        # Clean CLI entrypoints (zero hardcoded paths)
│   ├── train.py                  # Training CLI (EdgeAero-YOLO, P5 & head ablations)
│   ├── export_pgr_onnx.py        # Export .pt / naive ONNX -> COR-PGR ONNX + ORT check
│   ├── compile_rknn_trc.py       # Stage-4 TRC bound estimation & RKNN Toolkit2 INT8 compiler
│   ├── audit_cor_monotonicity.py # Full-validation COR monotonicity audit
│   ├── bench_rk3576_pipeline.py  # RK3576 1080P H.264 unpaced & paced real-time benchmark
│   ├── bench_rk3568_power.py     # RK3568 steady-state NPU loop for DC power measurement
│   └── bench_jetson_trt.py       # Jetson Orin NX TensorRT FP16 & per-model INT8 benchmark
├── configs/
│   └── dataset_example.yaml      # YOLO dataset configuration template
├── tests/
│   └── test_edgeaero.py          # Automated unit tests for all stages & bit-exact NEON
├── requirements.txt              # Host training & ONNX export dependencies
├── requirements_edge.txt         # Edge board (RK3568 / RK3576) runtime dependencies
└── LICENSE                       # MIT License
```

---

## Installation

### Host (Training, ONNX Export & TRC Bound Estimation)
```bash
pip install -r requirements.txt
```
> For `.rknn` INT8 compilation (`tools/compile_rknn_trc.py`), also install `rknn-toolkit2` (tested on v2.3.2) on an x86_64 Linux host.

### Edge Board (RK3568 / RK3576)
```bash
pip install -r requirements_edge.txt
# Install Rockchip rknn-toolkit-lite2 wheel matching your board Python version
```

---

## Quickstart

### 1. Train EdgeAero-YOLO (Stages 1 + 2)
```bash
python tools/train.py \
  --data configs/dataset_example.yaml \
  --weights yolo11n.pt \
  --variant SCB --head COR \
  --epochs 200 --imgsz 640 --batch 8 --nbs 64 --seed 42
```

### 2. Export Zero-Retrain COR-PGR ONNX (Stage 3)
```bash
python tools/export_pgr_onnx.py \
  --weights runs/edgeaero/SCB_COR_img640_s42/weights/best.pt \
  --out weights/edgeaero_pgr_640.onnx \
  --imgsz 640
```

### 3. Compile INT8 `.rknn` with TRC & Backward-Fusion Guard (Stage 4)
```bash
# Estimate TRC bounds only (works without rknn-toolkit2)
python tools/compile_rknn_trc.py \
  --onnx weights/edgeaero_pgr_640.onnx \
  --calib-list calib_200_train.txt \
  --imgsz 640 --tau 0.999 --bounds-only

# Full RKNN Toolkit2 INT8 compilation (disables fuse_align_conv_backward automatically)
python tools/compile_rknn_trc.py \
  --onnx weights/edgeaero_pgr_640.onnx \
  --calib-list calib_200_train.txt \
  --target rk3576 --imgsz 640 --tau 0.999 \
  --out-rknn weights/edgeaero_rk3576_int8.rknn
```

### 4. On-Board Real-Time Streaming & Power Benchmarking
```bash
# RK3576 30-FPS paced soft real-time 1080P H.264 benchmark (1800s for 30-min soak)
python tools/bench_rk3576_pipeline.py \
  --rknn weights/edgeaero_rk3576_int8.rknn \
  --video sample_1080p_30fps.mp4 \
  --mode paced --fps 30.0 --duration 1800

# RK3568 continuous steady-state NPU inference loop for DC-rail power measurement
python tools/bench_rk3568_power.py \
  --rknn weights/edgeaero_rk3568_int8.rknn \
  --imgsz 640 --duration 120

# Jetson Orin NX TensorRT FP16 benchmark (JetPack 6 / TRT 10.3, MAXN mode)
python tools/bench_jetson_trt.py \
  --onnx weights/edgeaero_pgr_640.onnx \
  --precision fp16 --imgsz 640 --iterations 300 --warmup 20

# Jetson Orin NX TensorRT INT8 benchmark (independent per-model 200-image entropy cache)
python tools/bench_jetson_trt.py \
  --onnx weights/edgeaero_pgr_640.onnx \
  --precision int8 --imgsz 640 \
  --calib-list calib_200_train.txt --num-calib 200 \
  --iterations 300 --warmup 20
```

### 5. Run Unit Tests
```bash
python tests/test_edgeaero.py
```

---

## License

This project is released under the [MIT License](LICENSE).
