#!/usr/bin/env python3
"""文章里的数都在这里算一遍。

出处分四类, 写在每一段的注释里:

  【复测】   gated-loops 仓库的原始日志 (github.com/123123213weqw/gated-loops, 提交 cfdd45b),
            经 extract.py 抽到 bench/raw.json
  【仓库记录】 仓库 README 里记的评测结果 (HumanEval 那组), 原始评测文件没有入库
  【论文】   Goyal 等 2017, McCandlish 等 2018, Cohen 等 2021
  推算      自己的计算, 前提写在注释里

Run:  python3 calc.py  ->  bench/calc_summary.json
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "bench", "raw.json")))
out = {}


def series_stats(name):
    s = R[name]["series"]
    first, last = s[0], s[-1]
    vals = [v for _, v in s]
    return {"n": len(s), "first_step": first[0], "first": first[1], "last_step": last[0], "last": last[1],
            "delta": last[1] - first[1], "min": min(vals), "max": max(vals),
            "per_step": (last[1] - first[1]) / (last[0] - first[0])}


# ---------------------------------------------------------------- 1. 一维二次型: 上限 2/L 从哪来
# 推算: 损失取 (1/2) L θ^2, 梯度 Lθ, 更新 θ <- (1 - ηL) θ. 收敛当且仅当 |1 - ηL| < 1, 即 0 < η < 2/L
L = 1.0
etas = [0.5, 1.0, 1.5, 2.1]
steps = 9
traj = {}
for e in etas:
    theta, pts = 1.0, [[0, 1.0]]
    for t in range(1, steps):
        theta = (1 - e * L) * theta
        pts.append([t, round(theta, 5)])
    traj[str(e)] = pts
out["quadratic"] = {"L": L, "theta0": 1.0, "eta_over_L": etas, "upper_bound": 2 / L,
                    "ratio": {str(e): round(1 - e * L, 3) for e in etas}, "trajectories": traj}

# ---------------------------------------------------------------- 2. 三组缩放门, 和一组旋转门
# 【复测】 门的值每 400 到 1000 步记一次, 这里是各循环位置上的均值再对头求平均
g = {k: series_stats(k) for k in ("scale_gate_1x", "scale_gate_50x", "scale_gate_50x_penalty", "rotation_gate_10x")}
for k, v in g.items():
    v["config"] = R[k]["config"]
# 同一个门在 1 倍和 50 倍学习率下, 每一步挪了多少; 旋转门也换算成每步, 好放在一起比
g["per_step_ratio_50x_vs_1x"] = round(abs(g["scale_gate_50x"]["per_step"]) / abs(g["scale_gate_1x"]["per_step"]), 1)
g["move_ratio_rot_vs_scale"] = round(abs(g["rotation_gate_10x"]["delta"]) / abs(g["scale_gate_1x"]["delta"]), 1)
out["gates"] = g

# ---------------------------------------------------------------- 3. 代码能力那一组
# 【仓库记录】 README: 合成 Python 语料上微调 1000 步, lr 1e-4, HumanEval pass@1 0.622 -> 0.000
#             评测用 eval_code.py, 164 道题; 原始评测文件没有入库, 只有 README 的记录
H = R["README"]
n = H["human_eval_tasks"]
before = H["human_eval_before"]
out["human_eval"] = {"tasks": n, "before": before, "after": H["human_eval_after"],
                     "before_correct": round(before * n), "after_correct": round(H["human_eval_after"] * n),
                     "implied_by_ratio": round(102 / n, 4),
                     "steps": H["finetune_steps"], "lr": H["finetune_lr"]}

# ---------------------------------------------------------------- 4. 验证损失: 一路降, 但降的不是能力
# 【复测】 q3 的评估点每 1000 步一次, 记的是验证块上的损失
q = {k: {"config": R[k]["config"], "series": R[k]["series"]} for k in ("qwen3_fixed_val", "qwen3_control_val")}
for k, v in q.items():
    s = v["series"]
    v["first"] = s[0]
    v["last"] = s[-1]
    v["drop"] = round(s[-1][1] - s[0][1], 4)
    v["drop_pct"] = round((s[0][1] - s[-1][1]) / s[0][1] * 100, 1)
out["val_loss"] = q

# ---------------------------------------------------------------- 5. 其它
out["misc"] = {
    "loopgate_lr": [H["loopgate_lr_peak"], H["loopgate_lr_final"]],
    "phase_change_steps": H["phase_change_steps"],
    "hop4": {"loops_needed": H["hop4_loops"], "steps": H["hop4_steps"]},
    "smollm135_config": R["smollm135_lr"],
    "two_scales_same_lr": {"lr": 1e-4, "optim": "adafactor", "small": "SmolLM-135M", "large": "Qwen3-1.7B"},
}

# ---------------------------------------------------------------- 5. 公开配方: 跨模型差多少, 按优化器分簇
# 【论文】 bench/industry.json, 每条带出处。峰值学习率取原文写的值
I = json.load(open(os.path.join(HERE, "bench", "industry.json")))
rows = I["rows"]
lrs = [r["lr"] for r in rows]
adam = [r["lr"] for r in rows if r["group"] == "adam"]
ada = [r["lr"] for r in rows if r["group"] == "adafactor"]
by = {r["model"]: r for r in rows}
out["industry"] = {
    "rows": rows,
    "lr_min": min(lrs), "lr_max": max(lrs), "lr_span": round(max(lrs) / min(lrs), 1),
    "adam_min": min(adam), "adam_max": max(adam), "adam_span": round(max(adam) / min(adam), 1),
    "adafactor": sorted(set(ada)),
    "adam_over_adafactor": round(max(adam) / max(ada), 2),
    "llama2_70b_over_7b": round(by["LLaMA 2 70B"]["lr"] / by["LLaMA 2 7B"]["lr"], 2),
    "olmo2_13b_over_7b": round(by["OLMo 2 13B"]["lr"] / by["OLMo 2 7B"]["lr"], 2),
    "batch_span": round(max(r["batch_tokens"] for r in rows if r["batch_tokens"]) /
                        min(r["batch_tokens"] for r in rows if r["batch_tokens"]), 1),
    "method": I["method"],
}

json.dump(out, open(os.path.join(HERE, "bench", "calc_summary.json"), "w"), indent=1, ensure_ascii=False)
for k, v in out.items():
    print(f"== {k}\n{json.dumps(v, ensure_ascii=False)}")
