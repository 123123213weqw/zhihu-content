#!/usr/bin/env python3
"""从 gated-loops 仓库的原始 jsonl 里抽出这篇文章要用的序列。

用法:  python3 -I extract.py <gated-loops 仓库路径>  ->  bench/raw.json

只做搬运和取均值, 不做任何推算; 推算都在 calc.py 里。
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = sys.argv[1]


def load(sub, tag):
    path = os.path.join(REPO, "results", sub, f"{tag}.jsonl")
    return [json.loads(line) for line in open(path)]


def gate_series(sub, tag, suffix="@L4"):
    """每个评估点记一次各循环位置上门的均值; 取后缀匹配的那一组, 再对所有头求均值。"""
    out = []
    for rec in load(sub, tag):
        gates = rec.get("gates")
        if not isinstance(gates, dict):
            continue
        key = next((k for k in gates if k.endswith(suffix)), None)
        if key is None:
            continue
        values = [v for v in gates[key].values() if isinstance(v, (int, float))]
        if values:
            out.append([rec["step"], sum(values) / len(values)])
    return out


def loss_series(sub, tag, key=("val_loss", "loss"), max_step=8000):
    """q3 的评估点写在 "loss" 里, 是每 1000 步在验证块上的损失。"""
    keys = (key,) if isinstance(key, str) else key
    out = []
    for rec in load(sub, tag):
        if "step" not in rec or rec["step"] > max_step:
            continue
        for k in keys:
            if k in rec:
                out.append([rec["step"], rec[k]])
                break
    return out


def config(sub, tag, keys):
    rec = load(sub, tag)[0]
    return {k: rec["config"][k] for k in keys if k in rec["config"]}


CONF_KEYS = ("variant", "model", "optim", "lr", "steps", "bs", "block", "layers", "d",
             "gate_lr_mult", "gate_penalty", "hops_max_train", "train_loops")

out = {
    "source": "github.com/123123213weqw/gated-loops, 提交 cfdd45b; results/ 下的原始 jsonl",
    "scale_gate_1x": {"config": config("loopgate", "r3_gate", CONF_KEYS), "series": gate_series("loopgate", "r3_gate")},
    "scale_gate_50x": {"config": config("loopgate", "dg_lr50", CONF_KEYS), "series": gate_series("loopgate", "dg_lr50")},
    "scale_gate_50x_penalty": {"config": config("loopgate", "dg_lr50_pen", CONF_KEYS), "series": gate_series("loopgate", "dg_lr50_pen")},
    "rotation_gate_10x": {"config": config("loopgate", "r9_rot_lr10_s0", CONF_KEYS), "series": gate_series("loopgate", "r9_rot_lr10_s0")},
    "qwen3_fixed_val": {"config": config("qwen3", "q3_fixed_s0", CONF_KEYS), "series": loss_series("qwen3", "q3_fixed_s0")},
    "qwen3_control_val": {"config": config("qwen3", "q3_control_s0", CONF_KEYS), "series": loss_series("qwen3", "q3_control_s0")},
    "smollm135_lr": config("retrofit2", "r2_control", CONF_KEYS),
    "README": {
        "human_eval_before": 0.622, "human_eval_after": 0.000, "human_eval_tasks": 164,
        "finetune_steps": 1000, "finetune_lr": 1e-4,
        "phase_change_steps": [1000, 1500], "hop4_loops": 6, "hop4_steps": 24000,
        "loopgate_lr_peak": 3e-4, "loopgate_lr_final": 3e-5,
        "scale_gate_init": 0.119, "scale_gate_after_6000": 0.121, "scale_gate_after_50x": 0.126,
    },
}

path = os.path.join(HERE, "bench", "raw.json")
json.dump(out, open(path, "w"), indent=1, ensure_ascii=False)
print("wrote", path)
for k, v in out.items():
    if isinstance(v, dict) and "series" in v:
        s = v["series"]
        print(f"  {k}: n={len(s)} first={s[0] if s else None} last={s[-1] if s else None}")
