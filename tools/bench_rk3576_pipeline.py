# -*- coding: utf-8 -*-
"""RK3576 1080P H.264 Soft Real-Time Pipeline Benchmark CLI.

Supports:
  - unpaced : Unpaced dual-worker NPU throughput mode (Core0 || Core1 + zero-copy NEON).
  - paced   : Deadline-constrained periodic arrival mode (e.g. 30.00 FPS, T_budget = 33.33 ms)
              separately tracking input frame drops and deadline misses, plus thermal/clock telemetry.

Requires `rknn-toolkit-lite2` and `opencv-python` on the RK3576 Linux board.
"""

import argparse
import json
import os
import queue
import re
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from edgeaero.pipeline import FastLetterboxPool, SeamlessH264Stream, reference_letterbox_nhwc


def read_rk3576_telemetry() -> dict:
    """Read RK3576 thermal zones, NPU/CPU clocks, and process RSS (MB)."""
    therms = {}
    for tz in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            therms[(tz / "type").read_text().strip()] = round(int((tz / "temp").read_text().strip()) / 1000.0, 2)
        except Exception:
            pass
    npu_mhz = 0.0
    for cand in [
        Path("/sys/devices/platform/27700000.npu/devfreq/27700000.npu/cur_freq"),
        Path("/sys/class/devfreq/27700000.npu/cur_freq"),
    ]:
        if cand.exists():
            try:
                npu_mhz = round(int(cand.read_text().strip()) / 1e6, 1)
                break
            except Exception:
                pass
    rss_mb = 0.0
    try:
        for line in Path(f"/proc/{os.getpid()}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss_mb = round(int(re.search(r"\d+", line).group()) / 1024.0, 2)
                break
    except Exception:
        pass
    return {"npu_MHz": npu_mhz, "rss_MB": rss_mb, "thermals_C": therms}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RK3576 1080P H.264 zero-copy NEON video pipeline benchmark.")
    p.add_argument("--rknn", type=str, required=True, help="Path to compiled RK3576 .rknn model.")
    p.add_argument("--video", type=str, required=True, help="Path to 1080P H.264 .mp4 stream.")
    p.add_argument("--mode", type=str, default="paced", choices=["unpaced", "paced"],
                   help="Operating regime: unpaced peak throughput or paced soft real-time.")
    p.add_argument("--fps", type=float, default=30.0, help="Target paced frame rate (default: 30.0).")
    p.add_argument("--duration", type=float, default=30.0, help="Benchmark duration in seconds (1800 for 30-min soak).")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--out-json", type=str, default="rk3576_pipeline_result.json")
    return p.parse_args()


def run_unpaced_dual_worker(rknn_path: str, video_path: str, imgsz: int, duration_s: float) -> dict:
    from rknnlite.api import RKNNLite

    cores = [RKNNLite.NPU_CORE_0, RKNNLite.NPU_CORE_1]
    rts = []
    for c in cores:
        rt = RKNNLite(verbose=False)
        assert rt.load_rknn(rknn_path) == 0
        assert rt.init_runtime(core_mask=c) == 0
        rts.append(rt)

    stream = SeamlessH264Stream(video_path)
    ok, first = stream.read()
    assert ok and first is not None
    pool = FastLetterboxPool(first.shape[0], first.shape[1], img_size=imgsz, pool_size=6)

    # Bit-exact verification against OpenCV reference implementation
    assert np.array_equal(pool.process(first), reference_letterbox_nhwc(first, imgsz)), "NEON letterbox mismatch!"

    q: queue.Queue = queue.Queue(maxsize=4)
    stop_evt = threading.Event()
    done_cnt = [0, 0]

    def worker(idx: int):
        rt = rts[idx]
        while True:
            item = q.get()
            if item is None:
                break
            rt.inference(inputs=[item], data_format=["nhwc"])
            done_cnt[idx] += 1

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(2)]
    for t in threads:
        t.start()

    t0 = time.perf_counter()
    while time.perf_counter() - t0 < duration_s:
        ok, frm = stream.read()
        if not ok:
            break
        q.put(pool.process(frm))

    for _ in range(2):
        q.put(None)
    for t in threads:
        t.join()
    elapsed = time.perf_counter() - t0

    stream.release()
    for rt in rts:
        rt.release()

    total = sum(done_cnt)
    return {
        "mode": "unpaced_dual_worker",
        "elapsed_s": round(elapsed, 3),
        "frames": total,
        "fps": round(total / elapsed, 2),
        "telemetry": read_rk3576_telemetry(),
    }


def run_paced_streaming(rknn_path: str, video_path: str, imgsz: int, target_fps: float, duration_s: float) -> dict:
    from rknnlite.api import RKNNLite

    rt = RKNNLite(verbose=False)
    assert rt.load_rknn(rknn_path) == 0
    assert rt.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1) == 0

    stream = SeamlessH264Stream(video_path)
    ok, first = stream.read()
    assert ok and first is not None
    pool = FastLetterboxPool(first.shape[0], first.shape[1], img_size=imgsz, pool_size=2)
    assert np.array_equal(pool.process(first), reference_letterbox_nhwc(first, imgsz)), "NEON letterbox mismatch!"

    # Warmup
    buf0 = pool.process(first)
    for _ in range(10):
        rt.inference(inputs=[buf0], data_format=["nhwc"])

    period_s = 1.0 / target_fps
    budget_ms = period_s * 1000.0
    max_frames = int(duration_s * target_fps) + 100
    e2e_ms = np.empty(max_frames, dtype=np.float32)

    t_origin = time.perf_counter()
    arrived = 0
    processed = 0
    dropped = 0
    missed = 0

    while True:
        now = time.perf_counter()
        if now - t_origin >= duration_s:
            break
        t_arr = t_origin + arrived * period_s
        if now < t_arr:
            time.sleep(t_arr - now)
        elif now - t_arr > period_s:
            # Skip overdue arrival slot as input drop
            dropped += 1
            arrived += 1
            continue

        t_f0 = time.perf_counter()
        ok, frm = stream.read()
        if not ok:
            break
        inp = pool.process(frm)
        rt.inference(inputs=[inp], data_format=["nhwc"])
        lat_ms = (time.perf_counter() - t_f0) * 1000.0

        if processed < max_frames:
            e2e_ms[processed] = lat_ms
        if lat_ms > budget_ms:
            missed += 1
        processed += 1
        arrived += 1

    elapsed = time.perf_counter() - t_origin
    stream.release()
    rt.release()

    arr = e2e_ms[:processed]
    return {
        "mode": "paced_soft_realtime",
        "target_fps": target_fps,
        "budget_ms": round(budget_ms, 3),
        "elapsed_s": round(elapsed, 2),
        "arrived_frames": arrived,
        "processed_frames": processed,
        "input_drops": dropped,
        "deadline_misses": missed,
        "compliance_pct": round(100.0 * (processed - missed) / max(1, processed), 3),
        "effective_fps": round(processed / elapsed, 3),
        "e2e_mean_ms": round(float(arr.mean()), 2) if processed else 0.0,
        "e2e_p95_ms": round(float(np.percentile(arr, 95)), 2) if processed else 0.0,
        "e2e_p99_ms": round(float(np.percentile(arr, 99)), 2) if processed else 0.0,
        "telemetry": read_rk3576_telemetry(),
    }


def main():
    args = parse_args()
    if args.mode == "unpaced":
        res = run_unpaced_dual_worker(args.rknn, args.video, args.imgsz, args.duration)
    else:
        res = run_paced_streaming(args.rknn, args.video, args.imgsz, args.fps, args.duration)
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
