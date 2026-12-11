# -*- coding: utf-8 -*-
"""RK3568 continuous steady-state NPU inference loop for synchronized DC-rail power measurement.

Runs continuous INT8 inference with a deterministic NHWC uint8 input while periodically logging
CPU/NPU frequencies, NPU utilization, SoC temperature, and throughput to a JSON telemetry file.

Requires `rknn-toolkit-lite2` on the RK3568 board.
"""

import argparse
import json
import os
import re
import signal
import time
from pathlib import Path

import numpy as np

STOP = False


def _handle_stop(_sig, _frame):
    global STOP
    STOP = True


signal.signal(signal.SIGTERM, _handle_stop)
signal.signal(signal.SIGINT, _handle_stop)


def read_rk3568_telemetry() -> dict:
    cpu_mhz = 0.0
    try:
        cpu_mhz = round(int(Path("/sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq").read_text().strip()) / 1e3, 1)
    except Exception:
        pass
    npu_mhz = 0.0
    try:
        npu_mhz = round(int(Path("/sys/class/devfreq/fde40000.npu/cur_freq").read_text().strip()) / 1e6, 1)
    except Exception:
        pass
    npu_load = -1
    try:
        txt = Path("/sys/kernel/debug/rknpu/load").read_text()
        m = re.search(r"(\d+)%", txt)
        if m:
            npu_load = int(m.group(1))
    except Exception:
        pass
    t_soc = 0.0
    for z in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            if "soc" in (z / "type").read_text().strip():
                t_soc = round(int((z / "temp").read_text().strip()) / 1000.0, 2)
                break
        except Exception:
            pass
    return {"cpu_MHz": cpu_mhz, "npu_MHz": npu_mhz, "npu_load_pct": npu_load, "T_soc_C": t_soc}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RK3568 steady-state NPU inference loop for DC power measurement.")
    p.add_argument("--rknn", type=str, required=True, help="Path to RK3568 .rknn model.")
    p.add_argument("--imgsz", type=int, default=640, help="Square detector input resolution.")
    p.add_argument("--duration", type=float, default=120.0, help="Run duration in seconds (0 = run until SIGINT/SIGTERM).")
    p.add_argument("--stat-file", type=str, default="rk3568_power_stats.json", help="Telemetry output JSON path.")
    p.add_argument("--warmup", type=int, default=10)
    return p.parse_args()


def main():
    from rknnlite.api import RKNNLite

    args = parse_args()
    model_path = Path(args.rknn)
    if not model_path.exists():
        raise FileNotFoundError(model_path)

    rng = np.random.default_rng(42)
    x = rng.integers(0, 256, size=(1, args.imgsz, args.imgsz, 3), dtype=np.uint8)

    rt = RKNNLite(verbose=False)
    assert rt.load_rknn(str(model_path)) == 0, f"load_rknn failed: {model_path}"
    assert rt.init_runtime() == 0, "init_runtime failed"

    for _ in range(args.warmup):
        rt.inference(inputs=[x], data_format=["nhwc"])

    stat_file = Path(args.stat_file)
    stat_file.parent.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    t_win = t_start
    win_n = 0
    tot_n = 0
    win_lat = []
    tot_lat_sum = 0.0

    try:
        while not STOP:
            t0 = time.perf_counter()
            rt.inference(inputs=[x], data_format=["nhwc"])
            t1 = time.perf_counter()
            dt_ms = (t1 - t0) * 1000.0
            win_lat.append(dt_ms)
            tot_lat_sum += dt_ms
            win_n += 1
            tot_n += 1

            elapsed = t1 - t_start
            if t1 - t_win >= 3.0 or (args.duration > 0 and elapsed >= args.duration):
                dt_w = max(1e-6, t1 - t_win)
                st = {
                    "model": model_path.stem,
                    "imgsz": args.imgsz,
                    "elapsed_s": round(elapsed, 1),
                    "total_calls": tot_n,
                    "win_fps": round(win_n / dt_w, 2),
                    "cum_fps": round(tot_n / elapsed, 2),
                    "win_lat_ms": round(sum(win_lat) / len(win_lat), 2),
                    "cum_lat_ms": round(tot_lat_sum / tot_n, 2),
                    "pid": os.getpid(),
                    **read_rk3568_telemetry(),
                }
                stat_file.write_text(json.dumps(st, indent=2), encoding="utf-8")
                print(json.dumps(st), flush=True)
                t_win = t1
                win_n = 0
                win_lat.clear()

            if args.duration > 0 and elapsed >= args.duration:
                break
    finally:
        rt.release()


if __name__ == "__main__":
    main()
