#!/usr/bin/env python3
"""agentic 调度一文的推算。

出处分三类:
  【代码】  vLLM V1 的 SchedulerConfig 与 gpu_model_runner (默认值, 桶列表)
  【公开数字】  DeepSeek-V3/R1 推理系统概览 (EP32 / EP144), C500 与 H100 的规格
  推算    自己的计算, 前提写在注释里

Run:  python3 calc.py  ->  bench/calc_summary.json
"""
from __future__ import annotations

import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(HERE, "bench", "sched.json")))
N = S["model"]["params"]
K = S["model"]["kv_bytes_per_token"]
CTX = S["contexts"]
out = {}


def tflops(hw):
    return (hw.get("tflops") or hw["bf16_gemm_tflops"]) * 1e12


def ridge(hw):
    return tflops(hw) / (hw["hbm_tbs"] * 1e12)


def ai_decode(b, l, b_w):
    """decode 一步: 2NB FLOP, 读 N*b_w 权重 + B*L*k 的 KV。"""
    return 2 * N * b / (N * b_w + b * l * K)


def ai_prefill(t, b_w):
    """prefill: 2NT FLOP, 读 N*b_w 权重, 写 T*k 的 KV (attention 的读另算)。"""
    return 2 * N * t / (N * b_w + t * K)


def b_star(hw, l, b_w):
    """AI(B)=ridge 的解; 分母不为正说明这条上下文下永远进不了算力受限。"""
    r = ridge(hw)
    den = 2 * N - r * l * K
    return None if den <= 0 else r * N * b_w / den


def capacity(hw, l, b_w):
    free = (hw["vram_gb"] - N * b_w / 1e9) * 1e9
    return max(0, int(free // (l * K)))


rows = []
for name, hw, b_w in (("C500 BF16", S["hardware"]["c500"], 2), ("H100 FP8", S["hardware"]["h100_fp8"], 1)):
    for l in CTX:
        cap = capacity(hw, l, b_w)
        bs = b_star(hw, l, b_w)
        rows.append({"hw": name, "ctx": l, "ridge": round(ridge(hw), 1), "b_star": None if bs is None else round(bs),
                     "capacity": cap, "reachable": bool(bs and bs <= cap),
                     "ai_at_cap": round(ai_decode(max(cap, 1), l, b_w), 1),
                     "ai_saturation": round(2 * N / (l * K), 1)})
out["boundary"] = rows
out["prefill_ai"] = {name: {str(t): round(ai_prefill(t, bw), 0) for t in (128, 512, 2048, 8192)}
                     for name, bw in (("C500 BF16", 2), ("H100 FP8", 1))}
out["ridge"] = {"C500 BF16": round(ridge(S["hardware"]["c500"]), 1), "H100 FP8": round(ridge(S["hardware"]["h100_fp8"]), 1)}

# chunk 取舍: 一个 prompt 切 n 块, 每块一步
cm = S["chunk_model"]
P, tp, td, slo = cm["prompt_tokens"], cm["prefill_us_per_token"] / 1000, cm["decode_step_ms"], cm["tpot_slo_ms"]
chunk_rows = []
for c in (64, 128, 250, 512, 1024, 2048, 4096, 8192):
    n = math.ceil(P / c)
    chunk_rows.append({"chunk": c, "steps": n, "ttft_ms": round(P * tp + n * td, 1), "tpot_ms": round(td + c * tp, 1)})
c_max = (slo - td) / tp
out["chunk"] = {"rows": chunk_rows, "tpot_limit_chunk": round(c_max), 
                "ttft_at_limit": round(P * tp + math.ceil(P / c_max) * td, 1),
                "ttft_unlimited": round(P * tp + td, 1)}

# 权重和 KV 的字节比: 一条 32K 的请求, KV 有多大; 几条就顶得上整个权重
out["kv_vs_weight"] = {"kv_gb_32k": round(32768 * K / 1e9, 2), "weight_gb_bf16": round(N * 2 / 1e9, 1),
                       "requests_to_match_weights": round(N * 2 / (32768 * K), 1)}

json.dump(out, open(os.path.join(HERE, "bench", "calc_summary.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, ensure_ascii=False, indent=1))
