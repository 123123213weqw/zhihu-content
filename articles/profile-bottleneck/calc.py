#!/usr/bin/env python3
"""profile 一文的推算。

出处分三类:
  【仓内记录】 kernvane 的 docs/developing/model/*.json 与 .md
  【公开方法】 Amdahl 1967, Roofline 2009, Gregg 2020
  推算       自己的计算, 前提写在注释里

Run:  python3 calc.py  ->  bench/calc_summary.json
"""
from __future__ import annotations

import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
P = json.load(open(os.path.join(HERE, "bench", "profile.json")))
out = {}

# ---------------------------------------------------------------- 算子预算
ops = P["operators"]
base_total = sum(o["baseline_ms"] for o in ops)
opt_total = sum(o["optimized_ms"] for o in ops)
rows = []
for o in ops:
    saved = o["baseline_ms"] - o["optimized_ms"]
    rows.append({
        "name": o["name"],
        "baseline_ms": o["baseline_ms"],
        "optimized_ms": o["optimized_ms"],
        "saved_ms": round(saved, 1),
        "share_before_pct": round(100 * o["baseline_ms"] / base_total, 1),
        "share_after_pct": round(100 * o["optimized_ms"] / opt_total, 1),
        "speedup": round(o["baseline_ms"] / o["optimized_ms"], 2),
    })
out["operators"] = rows
out["totals"] = {
    "baseline_ms": round(base_total, 1),
    "optimized_ms": round(opt_total, 1),
    "saved_ms": round(base_total - opt_total, 1),
    "reduction_pct": round(100 * (base_total - opt_total) / base_total, 1),
    "speedup": round(base_total / opt_total, 2),
}

# ---------------------------------------------------------------- 服务级
serving = []
for s in P["serving"]:
    if s["baseline_tok_s"] is None:
        serving.append({**s, "baseline_s": None, "derived_speedup": None, "saved_ms": None})
        continue
    b_s = s["input_tokens"] / s["baseline_tok_s"]
    o_s = s["input_tokens"] / s["prefill_tok_s"]
    serving.append({
        **s,
        "baseline_s": round(b_s, 3),
        "optimized_s": round(o_s, 3),
        "derived_speedup": round(b_s / o_s, 2),
        "saved_ms": round((b_s - o_s) * 1000, 1),
    })
out["serving"] = serving

e2e = next(x for x in serving if x["input_tokens"] == 8192)
out["attribution"] = {
    "operator_saved_s": round(out["totals"]["saved_ms"] / 1000, 3),
    "e2e_saved_s": round(e2e["saved_ms"] / 1000, 3),
    "operator_share_of_e2e_pct": round(100 * out["totals"]["saved_ms"] / e2e["saved_ms"], 1),
    "unattributed_s": round((e2e["saved_ms"] - out["totals"]["saved_ms"]) / 1000, 3),
}

# Amdahl: 只改这五个算子, p 是它们在 e2e 基线里的占比, s 是它们自己的加速比
p = out["totals"]["baseline_ms"] / e2e["baseline_s"] / 1000
s = out["totals"]["speedup"]
out["amdahl"] = {
    "p_pct": round(100 * p, 1),
    "s": s,
    "speedup_if_only_these": round(1 / ((1 - p) + p / s), 2),
    "measured_e2e_speedup": e2e["derived_speedup"],
}

# ---------------------------------------------------------------- mask 与上限
m = P["mask"]
density = m["topk"] / m["context"]
out["mask"] = {
    "density_pct": round(100 * density, 1),
    "theoretical_speedup": round(1 / density, 2),
    "measured_speedup": next(r["speedup"] for r in rows if r["name"] == "Masked MHA"),
}
out["mask"]["efficiency_pct"] = round(
    100 * out["mask"]["measured_speedup"] / out["mask"]["theoretical_speedup"], 1
)

# ---------------------------------------------------------------- 迭代次数
mb = P["microbench"]
iters = {}
for t in (4.2, 10.6, 27.3, 57.5, 76.0, 218.1):
    iters[str(t)] = {
        "iters_for_1s": math.ceil(1000 / t),
        "seconds_for_200_iters": round(200 * t / 1000, 1),
    }
out["bench_iters"] = iters

json.dump(out, open(os.path.join(HERE, "bench", "calc_summary.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, ensure_ascii=False, indent=1))
