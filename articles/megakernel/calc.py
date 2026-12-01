#!/usr/bin/env python3
"""megakernel 一文的推算。

出处分四类:
  【论文】  DeepSeek-V4 技术报告 (arXiv 2606.19348), Hazy Research 博客, 以及各张表注明的报告
  【代码】  DeepGEMM README 与 PR, TensorRT-LLM 的接入文档
  【公开数字】 全部原始值在 bench/megakernel.json
  推算    自己的计算, 前提写在注释里

Run:  python3 calc.py  ->  bench/calc_summary.json
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
M = json.load(open(os.path.join(HERE, "bench", "megakernel.json")))
out = {}

# ---------------------------------------------------------------- 1. DeepSeek Mega MoE: 门槛、实测强度、省下的时间
# 推算: 每个 token-expert 的计算量 6hd FLOP、通信量 3h 字节 (报告原文), 所以强度 = 2d FLOP/byte
#       要求带宽 = 实测算力 / (2d); 实测强度 = 算力 / 互连带宽
d_of = {"Flash": M["deepseek"]["shapes"]["Flash"]["intermediate"], "Pro": M["deepseek"]["shapes"]["Pro"]["intermediate"]}
rows = {}
for model, rs in M["deepseek"]["bench_ep8"].items():
    th = 2 * d_of[model]
    rs2 = []
    for r in rs:
        legacy = r["us"] * r["speedup"]
        item = dict(r, threshold=th, legacy_us=round(legacy, 1), saved_us=round(legacy - r["us"], 1),
                    saved_fraction_pct=round((1 - 1 / r["speedup"]) * 100, 1))
        if r["batch"] > 1:                      # batch=1 时互连只有 1 GB/s, 是四舍五入, 不参与强度计算
            item["intensity"] = round(r["tflops"] * 1000 / r["interconnect_gbs"], 0)
            item["required_gbs"] = round(r["tflops"] * 1000 / th, 1)
            item["intensity_ratio"] = round(item["intensity"] / th * 100, 1)
            item["bw_headroom"] = round(r["interconnect_gbs"] / item["required_gbs"] * 100, 1)
        rs2.append(item)
    rows[model] = rs2
out["deepseek"] = {"rows": rows, "threshold": {"Flash": 2 * d_of["Flash"], "Pro": 2 * d_of["Pro"]},
                   "shapes": M["deepseek"]["shapes"], "quotes": M["deepseek"]["report_quotes"]}

# 融合边界省下的 HBM 往返: 每个边界写一次读一次中间结果, 假设 4 个边界
# 推算: S = batch * hidden * 2 bytes (BF16); 时间 = 2S / 3.35 TB/s; 4 个边界相加
hbm = M["hazy"]["hbm_tbs"] * 1e12
flash = M["deepseek"]["bench_ep8"]["Flash"]
r512 = next(r for r in flash if r["batch"] == 512)
S = r512["batch"] * M["deepseek"]["shapes"]["Flash"]["hidden"] * 2
one_boundary_us = 2 * S / hbm * 1e6
saved512 = r512["us"] * r512["speedup"] - r512["us"]
launch_saved = 4 * M["hazy"]["launch_us_stream"]          # 五段并成一段, 省掉四次发射
rest = saved512 - 4 * one_boundary_us - launch_saved
out["hbm_roundtrip"] = {"batch": 512, "bytes_per_boundary": S, "one_boundary_us": round(one_boundary_us, 2),
                        "boundaries": 4, "total_us": round(4 * one_boundary_us, 1),
                        "saved_us": round(saved512, 1), "share_pct": round(4 * one_boundary_us / saved512 * 100, 1),
                        "launch_saved_us": round(launch_saved, 1), "launch_share_pct": round(launch_saved / saved512 * 100, 1),
                        "overlap_residual_us": round(rest, 1), "overlap_share_pct": round(rest / saved512 * 100, 1)}

# ---------------------------------------------------------------- 2. Hazy 的账: 发射、尾部、带宽
# 【公开数字】 2.1us 一次发射, 1.3us with graph; 16 层, 每层 7 个 kernel; 每次停滞 5us; 1350 -> 770 次/秒
HZ = M["hazy"]
launches = HZ["kernels_per_layer"] * HZ["layers"]
theo_ms = 1000 / HZ["vanilla_fps"]
real_ms = 1000 / HZ["stalled_fps"]
wave = -(-HZ["blocks_example"] // HZ["sms_example"])       # 向上取整
out["hazy"] = {
    "launches_per_forward": launches,
    "launch_ms_stream": round(launches * HZ["launch_us_stream"] / 1000, 3),
    "launch_ms_graph": round(launches * HZ["launch_us_graph"] / 1000, 3),
    "stall_ms": round(launches * HZ["stall_us"] / 1000, 3),
    "theoretical_ms": round(theo_ms, 3), "measured_ms": round(real_ms, 3),
    "gap_ms": round(real_ms - theo_ms, 3),
    "waves": wave, "wave_capacity": wave * HZ["sms_example"],
    "idle_sms_last_wave": wave * HZ["sms_example"] - HZ["blocks_example"],
    "wave_efficiency_pct": round(HZ["blocks_example"] / (wave * HZ["sms_example"]) * 100, 1),
    "bandwidth_gain_ratio": round(HZ["bandwidth_mega_pct"] / HZ["bandwidth_baseline_pct"], 2),
    "bubble_pct": round((1 - theo_ms / real_ms) * 100, 1),
}

# ---------------------------------------------------------------- 3. 重叠的上界和实测位置
# 推算: 若计算与通信完全串行, 时间 a+b; 完全重叠, max(a,b); 上界 2 (a=b 时)
out["overlap"] = {"upper_bound": 2.0,
                  "measured_min": min(r["speedup"] for rs in M["deepseek"]["bench_ep8"].values() for r in rs),
                  "measured_max": max(r["speedup"] for rs in M["deepseek"]["bench_ep8"].values() for r in rs)}

# ---------------------------------------------------------------- 4. 其它系统的数字
out["others"] = {"sglang": M["sglang"], "trtllm": M["trtllm"], "deepgemm": M["deepgemm"],
                 "critical": M["critical"], "flashmoe": M["others"]["flashmoe"], "mpk": M["others"]["mpk"],
                 "amk": M["others"]["amk"], "hazy_speedups": {k: HZ[k] for k in ("speedup_vllm_h100", "speedup_sglang_h100", "speedup_vllm_b200")}}

json.dump(out, open(os.path.join(HERE, "bench", "calc_summary.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, ensure_ascii=False, indent=1)[:4000])
