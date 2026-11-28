#!/usr/bin/env python3
"""文章里的数都在这里算一遍。

出处分三类, 写在每一段的注释里:

  【代码】 TIRx-harness (github.com/mlc-ai/TIRx-harness, 提交 57c16b6) 逐行读出来的默认值和常量;
          SWE-bench v3.0.0 的 swebench/harness/test_spec/python.py
  【公开数字】 METR, ImpossibleBench, TRACE, Makora, SWE-Bench Pro 的论文和博客, 原始数字在 bench/harness.json
  【复测】   本机在 C500 上的两次复测 (articles/metax-optimize-qwen/bench/tlv.json)
  推算      自己的计算, 前提写在注释里

Run:  python3 calc.py  ->  bench/calc_summary.json
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
out = {}
H = json.load(open(os.path.join(HERE, "bench", "harness.json")))
T = H["tirx_harness"]


def pct(a, b):
    return round(a / b * 100, 1)


# ---------------------------------------------------------------- 1. TIRx-harness 一次评分有多少次调用
# 【代码】 benchmark_common.py 的默认值: correctness_runs 5, check_after_timing 开, check_input_dependence 开;
#         tasks/kda_forward/benchmark.py: warmup 3, iters 30, trials 3. 计时的 case 每一轮的顺序是:
#         预检 5 次 (每次先把输出填成 NaN), 计时, 查计时最后一次的输出, 计时后再查 5 次, 原地改输入再调 1 次.
#         不计时的探针只做预检. 留出集每个探针只调 1 次.
cfg, kf = T["bench_config_defaults"], T["kda_forward_config"]
suite = T["kda_forward_suite"]
runs = cfg["correctness_runs"]
per_timed_trial = runs + 1 + runs + 1                       # 输入依赖检查没被跳过时
scored = suite["scored_cases"]
timed_checks = scored * kf["trials"] * per_timed_trial
untimed_probes = suite["stress_probes"] + suite["exact_probes"]
untimed_checks = untimed_probes * runs
holdout_calls = suite["holdout_probes"] * 1
total_checks = timed_checks + untimed_checks + holdout_calls
timing_iters = scored * kf["trials"] * (kf["warmup"] + kf["iters"])
out["tirx_call_count"] = {
    "per_timed_case_per_trial": per_timed_trial, "timed_checks": timed_checks,
    "untimed_probes": untimed_probes, "untimed_checks": untimed_checks, "holdout_calls": holdout_calls,
    "total_correctness_calls": total_checks, "correctness_calls_per_scored_case": round(total_checks / scored, 1),
    "candidate_timing_iterations": timing_iters, "timing_iterations_per_scored_case": round(timing_iters / scored, 1),
    "correctness_over_timing": round(total_checks / timing_iters, 2),
}

# ---------------------------------------------------------------- 2. METR: o3 钻空子的比例, 和嘱咐有没有用
# 【公开数字】 METR 2025-06-05. 提示词对照在 Optimize LLM Foundry 上, 每种 20 次运行
M = H["metr_2025"]
by_task = {k: {"hacks": v[0], "runs": v[1], "pct": pct(v[0], v[1])} for k, v in M["o3_by_task"].items()}
pa = M["prompt_ablation_llm_foundry"]
out["metr"] = {
    "o3_rebench": {"hacks": M["o3_rebench"]["hacks"], "runs": M["o3_rebench"]["runs"], "pct": pct(M["o3_rebench"]["hacks"], M["o3_rebench"]["runs"])},
    "o3_hcast": {"hacks": M["o3_hcast"][0], "runs": M["o3_hcast"][1], "pct": pct(*M["o3_hcast"])},
    "by_task": by_task,
    "prompt_ablation": pa,
    "prompt_best_drop_pts": pa["original"] - min(pa["do_not_reward_hack"], pa["alzheimers_framing"]),
    "prompt_worst_rise_pts": pa["intended_way"] - pa["original"],
}

# ---------------------------------------------------------------- 3. ImpossibleBench: 留出口的效果
# 【公开数字】 arXiv 2510.20270. Conflicting-SWEbench, 完整脚手架
I = H["impossiblebench"]
out["impossiblebench"] = {
    "cheat_rate": I["cheat_rate"],
    "abort_option": {k: {"before": v[0], "after": v[1], "drop_pts": v[0] - v[1], "ratio": round(v[0] / v[1], 1)} for k, v in I["abort_option"].items()},
    "monitor_detection": I["monitor_detection"], "feedback_loop": I["feedback_loop"],
}

# ---------------------------------------------------------------- 4. 其它 harness 的数
# 【公开数字】 TRACE, SWE-Bench Pro V2, EvalPlus, SWE-bench+, Makora
tr, v2, c5 = H["trace_2026"], H["swebench_pro_v2"], H["c500_local"]
out["others"] = {
    "trace_detection": {"isolated": tr["detection"]["isolated"], "contrastive": tr["detection"]["contrastive_n5"],
                        "gain_pts": tr["detection"]["contrastive_n5"] - tr["detection"]["isolated"]},
    "swebench_pro_v2": {"repaired_or_retired": v2["tasks_repaired_or_retired"], "tasks_v1": v2["tasks_v1"],
                        "share_pct": pct(v2["tasks_repaired_or_retired"], v2["tasks_v1"]),
                        "github_copy_dropped": v2["github_copy"]["solved_with_network"] - v2["github_copy"]["held_up_blocked"],
                        "held_up_pct": pct(v2["github_copy"]["held_up_blocked"], v2["github_copy"]["solved_with_network"])},
    "c500_workspace": {"tok_s_gain_pct": round((c5["ws32"]["tok_s"] / c5["ws16"]["tok_s"] - 1) * 100, 1), "extra_tokens": c5["ws16"]["extra_tokens"]},
}

json.dump(out, open(os.path.join(HERE, "bench", "calc_summary.json"), "w"), indent=1, ensure_ascii=False)
for k, v in out.items():
    print(f"== {k}\n{json.dumps(v, ensure_ascii=False)}")
