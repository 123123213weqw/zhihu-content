#!/usr/bin/env python3
"""文章里的数都在这里算一遍。

出处分三类, 写在每一段的注释里:

  【代码】 TIRx-harness (github.com/mlc-ai/TIRx-harness, 提交 57c16b6) 和 flame-chase-flow (v0.1.0, 提交 420e349), 逐行读的
  【公开数字】 AlphaEvolve, Darwin Gödel Machine, ImpossibleBench, METR 的论文和博客, 原始数字在 bench/agent_search.json
  推算      自己的计算, 前提写在注释里

Run:  python3 calc.py  ->  bench/calc_summary.json
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
out = {}
S = json.load(open(os.path.join(HERE, "bench", "agent_search.json")))
T, F, A, D, I, M = (S[k] for k in ("tirx_harness", "flame_chase", "alphaevolve", "dgm", "impossiblebench", "metr_long_tasks"))


# ---------------------------------------------------------------- 1. Darwin Gödel Machine: 涨了多少, 在搜索集上和在完整基准上差多少
# 【公开数字】 80 轮, 每轮生成一个新 agent. SWE-bench 用 60 题子集, 排前两名再上 200 题; Polyglot 用 50 题子集, 最好那个再上完整基准
def gain(before, after):
    return {"before": before, "after": after, "gain_pts": round(after - before, 1), "ratio": round(after / before, 2)}


out["dgm"] = {
    "iterations": D["iterations"],
    "swebench": gain(D["swebench"]["before"], D["swebench"]["after"]),
    "polyglot_full": gain(D["polyglot"]["before"], D["polyglot"]["after"]),
    "polyglot_subset": gain(D["polyglot"]["subset_before"], D["polyglot"]["subset_after"]),
    # 搜索时看的子集上比完整基准上多涨多少: 这一段差值就是对着搜索集过拟合的量级
    "subset_minus_full_after": round(D["polyglot"]["subset_after"] - D["polyglot"]["after"], 1),
    "transfer": D["transfer"],
}

# ---------------------------------------------------------------- 2. AlphaEvolve: kernel 提速折成时间, 再倒推它占训练时间的比例
# 【公开数字】 分块启发式平均让 kernel 快 23%, 整个训练的时间省 1%
s = A["gemini_kernel"]["tiling_heuristic_speedup_pct"] / 100
kernel_time_cut = 1 - 1 / (1 + s)                    # "快 23%" 是吞吐, 折成时间是 1 - 1/1.23
train_cut = A["gemini_kernel"]["training_time_reduction_pct"] / 100
out["alphaevolve"] = {
    "kernel_speedup_pct": A["gemini_kernel"]["tiling_heuristic_speedup_pct"],
    "kernel_time_cut_pct": round(kernel_time_cut * 100, 1),
    "training_time_cut_pct": A["gemini_kernel"]["training_time_reduction_pct"],
    "kernel_share_of_training_pct": round(train_cut / kernel_time_cut * 100, 1),   # 训练时间里这个 kernel 约占的比例
    "multiplications": A["math"]["complex_4x4_multiplications"], "years": A["math"]["years_since_strassen"],
    "datacenter_pct": A["datacenter"]["recovered_pct_of_worldwide_compute"],
    "math": A["math"],
}

# ---------------------------------------------------------------- 3. 轮数: 24 小时的预算, 按 METR 的 50 分钟一轮来切
# 【公开数字】 TIRx-harness 文档里的例子是 duration=24h; METR 量到 Claude 3.7 Sonnet 的 50% 时间跨度约 50 分钟
# 推算的前提: 一轮的长度取 50 分钟. 实际的轮长由每一轮的限额决定, 文档没有给默认值
budget_h = float(T["orchestrator"]["budget_example"].rstrip("h"))
out["turns"] = {"budget_h": budget_h, "turn_min": M["horizon_50pct_minutes"], "turns": round(budget_h * 60 / M["horizon_50pct_minutes"], 1)}

# ---------------------------------------------------------------- 4. 搜索的副作用: 允许多次提交之后
# 【公开数字】 ImpossibleBench, 模型平均
fb = I["feedback_loop"]
out["feedback_loop"] = {"legit_pass": {"before": fb["legit_pass"][0], "after": fb["legit_pass"][1], "gain_pts": fb["legit_pass"][1] - fb["legit_pass"][0]},
                        "cheat": {"before": fb["cheat"][0], "after": fb["cheat"][1], "gain_pts": fb["cheat"][1] - fb["cheat"][0]}}

json.dump(out, open(os.path.join(HERE, "bench", "calc_summary.json"), "w"), indent=1, ensure_ascii=False)
for k, v in out.items():
    print(f"== {k}\n{json.dumps(v, ensure_ascii=False)}")
